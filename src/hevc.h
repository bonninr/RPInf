// H.265 files (MP4, MOV, Annex B) through the decoder of the board, without any program between: pictures stay where the decoder
// writes them, in columns.
#pragma once
#include <memory>
#include <string>

#include "video.h"

namespace rpy {
// Nothing if the file is something else, if the board has no such decoder or if the stream uses what is not supported here. With
// `must` that is an error with the reason.
std::unique_ptr<Source> open_hevc(const std::string& name, bool must);
}  // namespace rpy
