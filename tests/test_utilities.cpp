#include <filesystem>
#include <fstream>

#include <boost/test/unit_test.hpp>

#include <utilities.hpp>

namespace {

// Temporary folder with one subfolder per camera
struct ImagesFixture {
  std::filesystem::path root =
      std::filesystem::temp_directory_path() / "mc_calib_test_utilities";

  ImagesFixture() {
    std::filesystem::remove_all(root);
    std::filesystem::create_directories(root);
  }
  ~ImagesFixture() { std::filesystem::remove_all(root); }

  std::filesystem::path addCamera(const std::string &name,
                                  const std::vector<std::string> &files) {
    const std::filesystem::path camera_dir = root / name;
    std::filesystem::create_directories(camera_dir);
    for (const std::string &file : files) {
      std::filesystem::create_directories((camera_dir / file).parent_path());
      std::ofstream(camera_dir / file) << "x";
    }
    return camera_dir;
  }
};

} // namespace

BOOST_AUTO_TEST_SUITE(CheckUtilities)

BOOST_AUTO_TEST_CASE(CameraNamesValid) {
  BOOST_CHECK_NO_THROW(
      McCalib::checkCameraNames({"cam_0", "DMS_sr00123", "_001", "tof-1"}));
}

BOOST_AUTO_TEST_CASE(CameraNamesInvalid) {
  BOOST_CHECK_THROW(McCalib::checkCameraNames({}), std::runtime_error);
  for (const std::string name : {"", "001", "DMS.sr00123", "cam 0", "камера"})
    BOOST_CHECK_THROW(McCalib::checkCameraNames({name}), std::runtime_error);
  BOOST_CHECK_THROW(McCalib::checkCameraNames({"cam_0", "cam_0"}),
                    std::runtime_error);
}

BOOST_FIXTURE_TEST_CASE(FramesMatchedByNameNotByPosition, ImagesFixture) {
  // "b" is missing in the second camera, extensions are different
  const auto frames = McCalib::matchFramesByName(
      {addCamera("cam_0", {"a.png", "b.png", "qqqr2.png"}),
       addCamera("cam_1", {"a.jpg", "qqqr2.TIF"})});

  BOOST_REQUIRE_EQUAL(frames.size(), 2);
  BOOST_REQUIRE_EQUAL(frames[0].size(), 3);
  BOOST_REQUIRE_EQUAL(frames[1].size(), 2);
  BOOST_CHECK_EQUAL(frames[0].at(2).filename(), "qqqr2.png");
  BOOST_CHECK_EQUAL(frames[1].at(0).filename(), "a.jpg");
  BOOST_CHECK_EQUAL(frames[1].count(1), 0);
  BOOST_CHECK_EQUAL(frames[1].at(2).filename(), "qqqr2.TIF");
}

BOOST_FIXTURE_TEST_CASE(OtherFilesAndSubfoldersIgnored, ImagesFixture) {
  const auto frames = McCalib::matchFramesByName({addCamera(
      "cam_0", {"0.png", "0.yaml", "0.json", "0.txt", "0.npy", "backup/1.png"})});

  BOOST_REQUIRE_EQUAL(frames[0].size(), 1);
  BOOST_CHECK_EQUAL(frames[0].at(0).filename(), "0.png");
}

BOOST_FIXTURE_TEST_CASE(WrongImageFoldersRejected, ImagesFixture) {
  const auto good = addCamera("good", {"0.png", "1.png"});
  const auto empty = addCamera("empty", {"0.txt"});
  const auto duplicate = addCamera("duplicate", {"0.png", "0.jpg"});
  const auto other_names = addCamera("other_names", {"0000.png", "0001.png"});

  for (const auto &bad : {root / "absent", empty, duplicate, other_names})
    BOOST_CHECK_THROW(McCalib::matchFramesByName({good, bad}),
                      std::runtime_error);
}

BOOST_AUTO_TEST_SUITE_END()
