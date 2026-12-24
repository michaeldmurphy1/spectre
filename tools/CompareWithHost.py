# Distributed under the MIT License.
# See LICENSE.txt for details.

"""Runs an input file of an executable with patches (all elements on the
device) and the same input with the host executable, and compares their
output.

The `HostComparison` section of the input file's metadata describes the host
run and the comparison:

```yaml
HostComparison:
  Executable: EvolveGhValenciaDivClean
  # Top-level options only the executable with patches has
  RemoveOptions: [Patches]
  # Options only the host executable has, merged into their groups
  AddOptions:
    Parallelization:
      ElementDistribution: NumGridPoints
    Evolution:
      LtsStepChoosers: []
  # Subfiles of the reductions file to compare, all columns but `SkipColumns`
  Reductions:
    - Subfile: Norms.dat
    - Subfile: TimeSteps.dat
      SkipColumns: [6, 7]  # Walltime
  # Whether to compare the volume data element by element
  Volume: True
  # Other H5 files to compare dataset by dataset (glob patterns), relative to
  # the largest value of each dataset, e.g. the worldtube data of
  # `BondiSachsInterpolation`, whose Bondi-Sachs quantities are derived with
  # radial derivatives and have values that are roundoff from cancellations
  H5Files: [BondiSachsCceR*.h5]
  AbsoluteTolerance: 1e-14
  RelativeTolerance: 1e-12
```

The file names of the output come from the `Observers` options.
"""

import argparse
import glob
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys

import h5py
import numpy as np
import yaml


def split_input_file(text):
    """The metadata and the options of an input file, as text"""
    match = re.search(r"^---\s*$", text, re.M)
    if match is None:
        return "", text
    return text[: match.start()], text[match.end() :]


def _null_only(resolvers):
    return {
        first: [(tag, regex) for tag, regex in entries if tag.endswith(":null")]
        for first, entries in resolvers.items()
    }


class _OptionsLoader(yaml.SafeLoader):
    """Reads all scalars as strings (except empty values), so that the options
    are written back as they were, e.g. `Off` doesn't become `false`"""


_OptionsLoader.yaml_implicit_resolvers = _null_only(
    yaml.SafeLoader.yaml_implicit_resolvers
)


class _OptionsDumper(yaml.SafeDumper):
    """Writes the strings of `_OptionsLoader` without quotes"""


_OptionsDumper.yaml_implicit_resolvers = _null_only(
    yaml.SafeDumper.yaml_implicit_resolvers
)


def merge(options, additions):
    """Adds the `additions` to the `options`, merging groups recursively"""
    for key, value in additions.items():
        if isinstance(value, dict) and isinstance(options.get(key), dict):
            merge(options[key], value)
        else:
            options[key] = value


def host_input_file(text):
    """The input file of the host run: the executable of the comparison, and
    the options without the top-level `RemoveOptions` and with the
    `AddOptions` (merged into their groups)"""
    metadata, options_text = split_input_file(text)
    comparison = yaml.load(metadata, Loader=_OptionsLoader)["HostComparison"]
    metadata = re.sub(
        r"^Executable:.*$",
        "Executable: " + comparison["Executable"],
        metadata,
        flags=re.M,
    )
    options = yaml.load(options_text, Loader=_OptionsLoader)
    for key in comparison.get("RemoveOptions", []):
        options.pop(key, None)
    merge(options, comparison.get("AddOptions", {}))
    return (
        metadata
        + "---\n"
        + yaml.dump(options, Dumper=_OptionsDumper, sort_keys=False, width=79)
    )


def run(command, run_directory):
    """Runs the `command` (with `--input-file`) in the `run_directory`, and
    after each checkpoint and exit (exit code 2, e.g.
    `CheckpointAndExitAfterWallclock`) restarts from the checkpoint, as the
    input file tests do"""
    os.makedirs(run_directory, exist_ok=True)
    index = command.index("--input-file")
    checkpoint = 0
    current = command
    while True:
        logging.info("Running %s in %s", " ".join(current), run_directory)
        result = subprocess.run(current, cwd=run_directory)
        if result.returncode != 2:
            break
        current = [
            *command[:index],
            "+restart",
            os.path.join("Checkpoints", f"Checkpoint_{checkpoint:04d}"),
            *command[index + 2 :],
        ]
        checkpoint += 1
    if result.returncode != 0:
        sys.exit(f"{' '.join(current)} exited with {result.returncode}")


class Comparison:
    """Compares the data of the patches with that of the host and records
    the largest differences"""

    def __init__(self, atol, rtol):
        self.atol = atol
        self.rtol = rtol
        self.failures = []
        # (difference relative to the largest host value, absolute difference,
        # label)
        self.differences = []

    def __call__(
        self, label, actual, expected, locate=None, relative_to_largest=False
    ):
        if actual.shape != expected.shape:
            self.failures.append(
                f"{label}: shape {actual.shape} != host {expected.shape}"
            )
            return
        difference = np.abs(actual - expected)
        if difference.size == 0:
            return
        scale = max(float(np.max(np.abs(expected))), 1e-300)
        self.differences.append(
            (
                float(np.max(difference)) / scale,
                float(np.max(difference)),
                label,
            )
        )
        if relative_to_largest:
            # Relative to the largest value instead of to each value, for data
            # with values that are roundoff from cancellations
            if np.max(difference) <= self.atol + self.rtol * scale:
                return
        elif np.allclose(actual, expected, atol=self.atol, rtol=self.rtol):
            return
        worst = np.unravel_index(
            np.argmax(difference - self.rtol * np.abs(expected)),
            difference.shape,
        )
        where = (
            locate(worst)
            if locate is not None
            else tuple(int(i) for i in worst)
        )
        self.failures.append(
            f"{label}: differs at {where}: {actual[worst]!r} vs host"
            f" {expected[worst]!r}"
        )

    def report(self):
        """Logs the largest differences, and the failures"""
        self.differences.sort(reverse=True)
        for relative, absolute, label in self.differences[:10]:
            logging.info(
                "Difference %.2e of the largest value (%.2e absolute): %s",
                relative,
                absolute,
                label,
            )
        if self.differences:
            relative, absolute, label = self.differences[0]
            print(f"LARGEST DIFFERENCE {relative:.3e} {absolute:.3e} {label}")
        for failure in self.failures[:20]:
            logging.error(failure)


def elements(group):
    """The slice of the data of each element in an observation"""
    names = (
        bytes(group["grid_names"][:])
        .decode()
        .split(group.attrs.get("grid_names_separator", ":"))
    )
    extents = np.array(group["total_extents"][:]).reshape(len(names), -1)
    offsets = np.concatenate([[0], np.cumsum(np.prod(extents, axis=1))])
    return {
        name: (slice(int(offsets[i]), int(offsets[i + 1])), tuple(extents[i]))
        for i, name in enumerate(names)
    }


def read_volume(files):
    """The data of each element in the volume files (e.g. one per node), by
    (subfile, observation): the element's extents and its float datasets"""
    result = {}
    for file in files:
        with h5py.File(file, "r") as h5:
            for subfile in [key for key in h5 if key.endswith(".vol")]:
                for observation, group in h5[subfile].items():
                    if not isinstance(group, h5py.Group):
                        continue
                    data = {
                        name: dataset[()]
                        for name, dataset in group.items()
                        if isinstance(dataset, h5py.Dataset)
                        and dataset.dtype.kind == "f"
                        and name != "total_extents"
                    }
                    observed = result.setdefault((subfile, observation), {})
                    for element, (where, extents) in elements(group).items():
                        observed[element] = (
                            extents,
                            {
                                name: values[where]
                                for name, values in data.items()
                            },
                        )
    return result


def compare_volume(comparison, patch_files, host_files):
    """Compares all tensor components at all observations, with the data of the
    patches put in the order of the host's elements"""
    patch_volume = read_volume(patch_files)
    host_volume = read_volume(host_files)
    if sorted(patch_volume) != sorted(host_volume):
        comparison.failures.append("different volume subfiles or observations")
        return
    for key, host_elements in host_volume.items():
        patch_elements = patch_volume[key]
        label = "/".join(key)
        if sorted(patch_elements) != sorted(host_elements) or any(
            patch_elements[name][0] != extents
            for name, (extents, _) in host_elements.items()
        ):
            comparison.failures.append(f"{label}: different elements or meshes")
            continue
        names = list(host_elements)
        ends = np.cumsum(
            [
                len(next(iter(host_elements[name][1].values()), []))
                for name in names
            ]
        )

        def locate(index):
            return names[int(np.searchsorted(ends, index[0], side="right"))]

        for dataset in host_elements[names[0]][1]:
            comparison(
                f"{key[0]}/{dataset}",
                np.concatenate([patch_elements[n][1][dataset] for n in names]),
                np.concatenate([host_elements[n][1][dataset] for n in names]),
                locate,
            )


def datasets(file):
    """The float datasets of the H5 `file`, by path"""
    result = {}
    with h5py.File(file, "r") as h5:

        def add(name, item):
            if isinstance(item, h5py.Dataset) and item.dtype.kind == "f":
                result[name] = item[()]

        h5.visititems(add)
    return result


def compare_h5_files(comparison, patterns, patch_directory, host_directory):
    """Compares all float datasets of the H5 files that match the glob
    `patterns` in the run directories, relative to the largest value of each
    dataset"""

    def files(directory):
        return sorted(
            os.path.relpath(file, directory)
            for pattern in patterns
            for file in glob.glob(os.path.join(directory, pattern))
        )

    host_files = files(host_directory)
    if not host_files or files(patch_directory) != host_files:
        comparison.failures.append(
            f"H5 files {patterns}: the patches wrote"
            f" {files(patch_directory)} and the host {host_files}"
        )
        return
    for file in host_files:
        patch_data = datasets(os.path.join(patch_directory, file))
        host_data = datasets(os.path.join(host_directory, file))
        if sorted(patch_data) != sorted(host_data):
            comparison.failures.append(f"{file}: different datasets")
            continue
        for name, host_values in host_data.items():
            comparison(
                f"{file}/{name}",
                patch_data[name],
                host_values,
                relative_to_largest=True,
            )


def compare_with_host(
    input_file,
    bin_directory,
    run_directory,
    patch_exec,
    patch_launcher=(),
    patch_args=(),
    host_args=(),
):
    bin_directory = os.path.abspath(bin_directory)
    with open(input_file) as open_input_file:
        text = open_input_file.read()
    metadata, options_text = split_input_file(text)
    host_comparison = yaml.safe_load(metadata)["HostComparison"]
    observers = yaml.safe_load(options_text)["Observers"]
    comparison = Comparison(
        atol=float(host_comparison.get("AbsoluteTolerance", 1e-14)),
        rtol=float(host_comparison.get("RelativeTolerance", 1e-12)),
    )

    shutil.rmtree(run_directory, ignore_errors=True)
    patch_directory = os.path.join(run_directory, "Patches")
    host_directory = os.path.join(run_directory, "Host")
    os.makedirs(host_directory)
    host_input = os.path.join(host_directory, os.path.basename(input_file))
    with open(host_input, "w") as open_host_input:
        open_host_input.write(host_input_file(text))
    run(
        [
            *patch_launcher,
            os.path.join(bin_directory, patch_exec),
            "--input-file",
            os.path.abspath(input_file),
            *patch_args,
        ],
        patch_directory,
    )
    run(
        [
            os.path.join(bin_directory, host_comparison["Executable"]),
            "--input-file",
            host_input,
            *host_args,
        ],
        host_directory,
    )

    reductions = observers["ReductionFileName"] + ".h5"
    with (
        h5py.File(os.path.join(patch_directory, reductions), "r") as patch_h5,
        h5py.File(os.path.join(host_directory, reductions), "r") as host_h5,
    ):
        for check in host_comparison.get("Reductions", []):
            subfile = check["Subfile"]
            # In the order of the observation values: observers write the
            # rows in the order their reductions complete, which may differ
            # (e.g. during the self start)
            host_data = host_h5[subfile][()]
            host_data = host_data[np.argsort(host_data[:, 0], kind="stable")]
            patch_data = patch_h5[subfile][()]
            patch_data = patch_data[
                np.argsort(patch_data[:, 0], kind="stable")
            ]
            skip_columns = [
                int(column) for column in check.get("SkipColumns", [])
            ]
            columns = [
                column
                for column in range(host_data.shape[-1])
                if column not in skip_columns
            ]
            comparison(
                subfile, patch_data[..., columns], host_data[..., columns]
            )
    if host_comparison.get("Volume", False):
        # One file per node (process), e.g. Volume0.h5 and Volume1.h5
        pattern = re.compile(
            re.escape(observers["VolumeFileName"]) + r"\d+\.h5"
        )

        def volume_files(directory):
            return sorted(
                os.path.join(directory, name)
                for name in os.listdir(directory)
                if pattern.fullmatch(name)
            )

        compare_volume(
            comparison,
            volume_files(patch_directory),
            volume_files(host_directory),
        )
    if "H5Files" in host_comparison:
        compare_h5_files(
            comparison,
            host_comparison["H5Files"],
            patch_directory,
            host_directory,
        )
    comparison.report()
    if comparison.failures:
        sys.exit(
            "The patches differ from the host in"
            f" {len(comparison.failures)} checks"
        )
    logging.info("The patches agree with the host")
    shutil.rmtree(run_directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", required=True)
    parser.add_argument("--executable", required=True)
    parser.add_argument("--bin-directory", required=True)
    parser.add_argument("--run-directory", required=True)
    parser.add_argument(
        "--patch-launcher",
        default="",
        help=(
            "Command that launches the executable with patches, e.g."
            " 'mpirun -np 2 --bind-to none'"
        ),
    )
    parser.add_argument(
        "--patch-args",
        default="",
        help="Arguments of the executable with patches, e.g. '+ppn 2'",
    )
    parser.add_argument(
        "--host-args",
        default="",
        help="Arguments of the host executable, e.g. '+p 4'",
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    compare_with_host(
        args.input_file,
        args.bin_directory,
        args.run_directory,
        args.executable,
        shlex.split(args.patch_launcher),
        shlex.split(args.patch_args),
        shlex.split(args.host_args),
    )
