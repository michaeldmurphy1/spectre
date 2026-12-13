// Distributed under the MIT License.
// See LICENSE.txt for details.

#include "Framework/TestingFramework.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <memory>
#include <numbers>
#include <set>
#include <vector>

#include "DataStructures/DataVector.hpp"
#include "DataStructures/Tensor/Tensor.hpp"
#include "Domain/BlockLogicalCoordinates.hpp"
#include "Domain/CoordinateMaps/Distribution.hpp"
#include "Domain/Creators/DomainCreator.hpp"
#include "Domain/Creators/Sphere.hpp"
#include "Domain/Creators/SphericalShells.hpp"
#include "Domain/Creators/TimeDependence/RotationAboutZAxis.hpp"
#include "Domain/Domain.hpp"
#include "Domain/ElementLogicalCoordinates.hpp"
#include "Domain/Structure/BlockId.hpp"
#include "Domain/Structure/ElementId.hpp"
#include "Domain/Structure/InitialElementIds.hpp"
#include "Evolution/Patches/ElementsWithPoints.hpp"
#include "Utilities/Algorithm.hpp"
#include "Utilities/Literals.hpp"

namespace {
// Points on spheres of the `radii`, including points in the planes y = 0 and
// z = 0, which are on the boundaries of elements
tnsr::I<DataVector, 3, Frame::Inertial> sphere_points(
    const std::vector<double>& radii) {
  const size_t number_of_thetas = 5;
  const size_t number_of_phis = 8;
  const size_t size = radii.size() * number_of_thetas * number_of_phis;
  tnsr::I<DataVector, 3, Frame::Inertial> result{size};
  size_t p = 0;
  for (const double radius : radii) {
    for (size_t t = 0; t < number_of_thetas; ++t) {
      const double theta = std::numbers::pi * (static_cast<double>(t) + 0.5) /
                           static_cast<double>(number_of_thetas);
      for (size_t f = 0; f < number_of_phis; ++f) {
        const double phi = 2.0 * std::numbers::pi * static_cast<double>(f) /
                           static_cast<double>(number_of_phis);
        get<0>(result)[p] = radius * sin(theta) * cos(phi);
        get<1>(result)[p] = radius * sin(theta) * sin(phi);
        get<2>(result)[p] = radius * cos(theta);
        ++p;
      }
    }
  }
  return result;
}

// The indices of the `points` that the event
// `intrp::Events::InterpolateWithoutInterpComponent` of the element sends on a
// `DgElementArray`: the points mapped into the element's block, then
// `element_logical_coordinates` with only the element
std::set<size_t> points_sent(
    const Domain<3>& domain, const ElementId<3>& element_id,
    const tnsr::I<DataVector, 3, Frame::Inertial>& points, const double time,
    const domain::FunctionsOfTimeMap& functions_of_time) {
  std::vector<BlockLogicalCoords<3>> block_logical(get<0>(points).size());
  for (size_t p = 0; p < get<0>(points).size(); ++p) {
    const tnsr::I<double, 3, Frame::Inertial> point{
        {{get<0>(points)[p], get<1>(points)[p], get<2>(points)[p]}}};
    auto coords = block_logical_coordinates_single_point(
        point, domain.blocks()[element_id.block_id()], time, functions_of_time);
    if (coords.has_value()) {
      block_logical[p] = make_id_pair(domain::BlockId(element_id.block_id()),
                                      std::move(*coords));
    }
  }
  const auto holders =
      element_logical_coordinates(std::vector{element_id}, block_logical);
  if (not holders.contains(element_id)) {
    return {};
  }
  const auto& offsets = holders.at(element_id).offsets;
  return {offsets.begin(), offsets.end()};
}

void check(const DomainCreator<3>& creator, const std::vector<double>& radii,
           const double time) {
  const auto domain = creator.create_domain();
  const auto functions_of_time = creator.functions_of_time();
  const auto element_ids =
      initial_element_ids(creator.initial_refinement_levels());
  const auto points = sphere_points(radii);
  const auto selected = evolution::patches::elements_with_points(
      domain, element_ids, points, time, functions_of_time);
  // The selected elements send points on a `DgElementArray`, and together
  // they send all points that any element sends there
  std::set<size_t> sent_by_any{};
  for (const auto& element_id : element_ids) {
    const auto sent =
        points_sent(domain, element_id, points, time, functions_of_time);
    sent_by_any.insert(sent.begin(), sent.end());
  }
  CHECK(sent_by_any.size() == get<0>(points).size());
  std::set<size_t> sent_by_selected{};
  for (const size_t i : selected) {
    const auto sent =
        points_sent(domain, element_ids[i], points, time, functions_of_time);
    CHECK_FALSE(sent.empty());
    sent_by_selected.insert(sent.begin(), sent.end());
  }
  CHECK(sent_by_selected == sent_by_any);
  // The elements of a patch, every other element: the selected ones among
  // them, since each point is assigned to one element of the domain
  std::vector<ElementId<3>> patch_ids{};
  std::vector<size_t> expected{};
  for (size_t i = 0; i < element_ids.size(); i += 2) {
    if (alg::found(selected, i)) {
      expected.push_back(patch_ids.size());
    }
    patch_ids.push_back(element_ids[i]);
  }
  CHECK(evolution::patches::elements_with_points(
            domain, patch_ids, points, time, functions_of_time) == expected);
  // No points
  CHECK(evolution::patches::elements_with_points(
            domain, element_ids, tnsr::I<DataVector, 3, Frame::Inertial>{},
            time, functions_of_time)
            .empty());
}
}  // namespace

SPECTRE_TEST_CASE("Unit.Evolution.Patches.ElementsWithPoints",
                  "[Unit][Evolution]") {
  // Wedges refined in all directions, so that the points in the planes y = 0
  // and z = 0 and the sphere through the radial element boundary are on the
  // boundaries of elements
  check(domain::creators::Sphere{0.9, 2.9, domain::creators::Sphere::Excision{},
                                 1_st, 4_st, true},
        {1.9, 2.4}, 0.0);
  // Rotating spherical-harmonic shells, with the maps at a later time
  check(
      domain::creators::SphericalShells{
          0.9,
          2.9,
          2,
          6,
          7,
          {},
          domain::CoordinateMaps::Distribution::Linear,
          std::make_unique<
              domain::creators::time_dependence::RotationAboutZAxis<3>>(
              0.0, 0.0, 0.1, 0.0)},
      {1.3, 2.4}, 1.5);
}
