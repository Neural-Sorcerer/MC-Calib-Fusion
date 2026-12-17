#include "utilities.hpp"

#include <algorithm>
#include <cctype>
#include <numeric>
#include <regex>
#include <set>
#include <stdexcept>

#include "logger.h"

namespace McCalib {

namespace {

/**
 * @brief List the images of one camera (subfolders are not searched)
 *
 * @param camera_dir folder with the images of the camera
 *
 * @return image name without extension -> image path
 */
std::map<std::string, std::filesystem::path>
listImages(const std::filesystem::path &camera_dir) {
  static const std::set<std::string> allowed_exts = {
      ".jpg", ".jpeg", ".png", ".bmp", ".jp2", ".tif", ".tiff"};

  if (!std::filesystem::is_directory(camera_dir)) {
    throw std::runtime_error("Camera folder doesn't exist: " +
                             camera_dir.string());
  }

  std::map<std::string, std::filesystem::path> images;
  for (const auto &entry : std::filesystem::directory_iterator(camera_dir)) {
    const std::filesystem::path &path = entry.path();
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return std::tolower(c); });
    if (!entry.is_regular_file() || allowed_exts.count(ext) == 0)
      continue;

    const auto [it, is_new] = images.emplace(path.stem().string(), path);
    if (!is_new) {
      throw std::runtime_error("Two images with the same name: " +
                               it->second.string() + " and " + path.string());
    }
  }

  if (images.empty())
    throw std::runtime_error("No images in " + camera_dir.string());
  return images;
}

} // namespace

/**
 * @brief Check that the camera names can be used as folder names and YAML keys
 *
 * @param camera_names names from the "camera_names" list of the config
 */
void checkCameraNames(const std::vector<std::string> &camera_names) {
  if (camera_names.empty()) {
    throw std::runtime_error(
        "\"camera_names\" is missing or empty in the config. It replaces "
        "\"number_camera\" and \"cam_prefix\", for example: "
        "camera_names: [\"cam_0\", \"cam_1\"]");
  }

  // cv::FileStorage rejects any other key
  static const std::regex allowed_name("[A-Za-z_][A-Za-z0-9_-]*");
  std::set<std::string> unique_names;
  for (const std::string &name : camera_names) {
    if (!std::regex_match(name, allowed_name)) {
      throw std::runtime_error(
          "Invalid camera name \"" + name +
          "\": use only latin letters, digits, '_' and '-', and start with a "
          "letter or '_'");
    }
    if (!unique_names.insert(name).second)
      throw std::runtime_error("Duplicate camera name \"" + name + "\"");
  }
}

/**
 * @brief Match the images of all cameras by name (without extension)
 *
 * Images with the same name are one frame. The frame index is the position of
 * the name in the sorted list of all names. If a camera has no image for a
 * frame, only this camera is skipped in this frame.
 *
 * @param camera_dirs image folder of each camera
 *
 * @return for each camera: frame index -> image path
 */
std::vector<std::map<int, std::filesystem::path>>
matchFramesByName(const std::vector<std::filesystem::path> &camera_dirs) {
  std::vector<std::map<std::string, std::filesystem::path>> images;
  std::map<std::string, int> nb_cams_per_frame;
  for (const auto &camera_dir : camera_dirs) {
    images.push_back(listImages(camera_dir));
    for (const auto &[name, path] : images.back())
      ++nb_cams_per_frame[name];
  }

  std::vector<std::map<int, std::filesystem::path>> frames(camera_dirs.size());
  for (std::size_t cam = 0; cam < camera_dirs.size(); ++cam) {
    constexpr std::size_t max_listed = 10;
    std::size_t nb_missing = 0;
    std::string missing_names;
    bool has_shared_frame = false;
    int frame_idx = 0;
    for (const auto &[name, nb_cams] : nb_cams_per_frame) {
      const auto it = images[cam].find(name);
      if (it != images[cam].end()) {
        frames[cam][frame_idx] = it->second;
        has_shared_frame |= nb_cams > 1;
      } else if (++nb_missing <= max_listed) {
        missing_names += " " + name;
      }
      ++frame_idx;
    }

    if (camera_dirs.size() > 1 && !has_shared_frame) {
      throw std::runtime_error("No image in " + camera_dirs[cam].string() +
                               " has the same name as an image of another "
                               "camera");
    }
    if (nb_missing > 0) {
      LOG_WARNING << camera_dirs[cam] << " has no image for " << nb_missing
                  << " of " << nb_cams_per_frame.size()
                  << " frames, the camera is skipped in them:" << missing_names
                  << (nb_missing > max_listed ? " ..." : "");
    }
  }
  return frames;
}

std::filesystem::path convertStrToPath(const std::string &item_name) {
  const std::filesystem::path path(item_name);
  return path;
}

std::vector<std::filesystem::path>
convertVecStrToVecPath(const std::vector<std::string> &input) {
  std::vector<std::filesystem::path> out;
  out.reserve(input.size());
  for (const std::string &item : input) {
    const std::filesystem::path path(item);
    out.push_back(path);
  }
  return out;
}

#if (defined(CV_VERSION_MAJOR) && CV_VERSION_MAJOR <= 4 && \
     defined(CV_VERSION_MINOR) && CV_VERSION_MINOR < 7)

std::map<int, cv::Ptr<cv::aruco::CharucoBoard>>
createCharucoBoards(const unsigned int num_board,
                    const std::vector<int> &number_x_square_per_board,
                    const std::vector<int> &number_y_square_per_board,
                    const float length_square, const float length_marker,
                    const cv::Ptr<cv::aruco::Dictionary> dict) {
  std::map<int, cv::Ptr<cv::aruco::CharucoBoard>> charuco_boards;
  int offset_count = 0;
  for (std::size_t i = 0; i < num_board; i++) {
    // declare the board
    cv::Ptr<cv::aruco::CharucoBoard> charuco = cv::aruco::CharucoBoard::create(
        number_x_square_per_board[i], number_y_square_per_board[i],
        length_square, length_marker, dict);
    // If it is the first board then just use the standard idx
    if (i != 0) {
      int id_offset = charuco_boards[i - 1]->ids.size() + offset_count;
      offset_count = id_offset;
      for (auto &id : charuco->ids) {
        id += id_offset;
      }
    }
    charuco_boards[i] = charuco;
  }
  assert(charuco_boards.size() == num_board);
  return charuco_boards;
}

std::vector<cv::Mat>
createCharucoBoardsImages(const unsigned int num_board,
                          const std::vector<int> &number_x_square_per_board,
                          const std::vector<int> &number_y_square_per_board,
                          const float length_square, const float length_marker,
                          const std::vector<int> &resolution_x_per_board,
                          const std::vector<int> &resolution_y_per_board) {
  cv::Ptr<cv::aruco::Dictionary> dict =
      cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_1000);
  const std::map<int, cv::Ptr<cv::aruco::CharucoBoard>> charuco_boards =
      createCharucoBoards(num_board, number_x_square_per_board,
                          number_y_square_per_board, length_square,
                          length_marker, dict);

  std::vector<cv::Mat> charuco_boards_images;
  charuco_boards_images.reserve(num_board);
  for (auto const &[i, charuco_board] : charuco_boards) {
    cv::Mat board_image;
    charuco_board->draw(
        cv::Size(resolution_x_per_board[i], resolution_y_per_board[i]),
        board_image, 10, 1);
    charuco_boards_images.push_back(board_image);
  }
  return charuco_boards_images;
}

#else

std::map<int, cv::Ptr<cv::aruco::CharucoBoard>>
createCharucoBoards(const unsigned int num_board,
                    const std::vector<int> &number_x_square_per_board,
                    const std::vector<int> &number_y_square_per_board,
                    const float length_square,
                    const float length_marker,
                    const cv::aruco::Dictionary &dict) {
  std::map<int, cv::Ptr<cv::aruco::CharucoBoard>> charuco_boards;
  int offset_count = 0;
  
  for (std::size_t i = 0; i < num_board; i++) {
    if (i == 0) {
      // if it is the first board then just use the standard idx
      charuco_boards[i] = cv::makePtr<cv::aruco::CharucoBoard>(
          cv::aruco::CharucoBoard(
            cv::Size(
              number_x_square_per_board[i],
              number_y_square_per_board[i]
            ),
            length_square,
            length_marker,
            dict));
    } else {
      int id_offset = charuco_boards[i - 1]->getIds().size() + offset_count;
      offset_count = id_offset;

      const std::size_t num_idxs = charuco_boards[i - 1]->getIds().size();
      std::vector<int> cur_ids(num_idxs);
      std::iota(cur_ids.begin(), cur_ids.end(), id_offset);

      charuco_boards[i] = cv::makePtr<cv::aruco::CharucoBoard>(
        cv::aruco::CharucoBoard(
          cv::Size(
            number_x_square_per_board[i],
            number_y_square_per_board[i]
          ),
          length_square,
          length_marker,
          dict,
          cur_ids));
    }
  }
  assert(charuco_boards.size() == num_board);
  return charuco_boards;
}

std::vector<cv::Mat>
createCharucoBoardsImages(const unsigned int num_board,
                          const std::vector<int> &number_x_square_per_board,
                          const std::vector<int> &number_y_square_per_board,
                          const float length_square,
                          const float length_marker,
                          const std::vector<int> &resolution_x_per_board,
                          const std::vector<int> &resolution_y_per_board) {
  const cv::aruco::Dictionary dict =
      cv::aruco::getPredefinedDictionary(cv::aruco::DICT_6X6_1000);
  const std::map<int, cv::Ptr<cv::aruco::CharucoBoard>> charuco_boards =
      createCharucoBoards(
        num_board,
        number_x_square_per_board,
        number_y_square_per_board,
        length_square,
        length_marker,
        dict
      );

  std::vector<cv::Mat> charuco_boards_images;
  charuco_boards_images.reserve(num_board);

  for (auto const &[i, charuco_board] : charuco_boards) {
    cv::Mat board_image;
    charuco_board->generateImage(
      cv::Size(
        resolution_x_per_board[i],
        resolution_y_per_board[i]
      ),
      board_image, 10, 1
      );
    charuco_boards_images.push_back(board_image);
  }

  return charuco_boards_images;
}

#endif

} // namespace McCalib