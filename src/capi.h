// The engine for other languages: plain C, used by python/rpinf. No exception leaves these functions. Where something fails they
// return a null pointer or -1, and rpy_error() says why. A model, a tracker and a video may be used by one thread at a time.
#pragma once
#include <stddef.h>
#include <stdint.h>

#define RPY_API __attribute__((visibility("default")))
#ifdef __cplusplus
extern "C" {
#endif
typedef struct rpy_model rpy_model;
typedef struct rpy_tracker rpy_tracker;
typedef struct rpy_video rpy_video;
// rpy::Picture. Kinds: 0 NV12, 1 I420, 2 YUYV, 3 RGB, 4 BGR; for the last two only y, w, h, line and kind count.
typedef struct { uint8_t *y, *uv, *v; int64_t line, column; int32_t w, h, kind, bt601, full; } rpy_picture;
// whole: classes of the whole picture instead of objects; masks: cells per row of a mask, or 0
typedef struct { int32_t width, height, classes, points, whole, masks, turned, stretched, outputs; } rpy_info;

RPY_API const char* rpy_error(void);                    // of the last call that failed on this thread
RPY_API int rpy_version(void);                          // of this interface

// raw: compute every output map in full, for rpy_run()
RPY_API rpy_model* rpy_open(const char* path, int threads, int raw);
RPY_API void rpy_close(rpy_model*);
RPY_API int rpy_about(const rpy_model*, rpy_info* to);
// Objects, the best first, in pixels of the picture: x0 y0 x1 y1 score class angle, then x y score of every point. out has room for
// most rows; returns how many there are. Nothing keeps a pointer to the picture.
RPY_API int rpy_detect(rpy_model*, const rpy_picture*, float threshold, float iou, int most, float* out);
RPY_API int rpy_classify(rpy_model*, const rpy_picture*, int most, float* out);     // rows of class, score
// Masks of the last rpy_detect(): size is columns and rows of its cells, place where they lie in the picture (x, y, and the size of a cell).
// Returns the number of cells of all masks together, which rpy_cells() copies as fp16: above 0 on the object.
RPY_API int64_t rpy_masks(rpy_model*, int32_t (*size)[2], float (*place)[4]);
RPY_API int rpy_cells(const rpy_model*, uint16_t* out);
// Sets the bytes of a picture of w x h to 1 where a mask is, within box.
RPY_API int rpy_fill(const uint16_t* cells, const int32_t size[2], const float place[4], const float box[4], uint8_t* out, int w, int h);

// n pixels from three planes of n values: the bytes nearest to factor * value + term. Returns how far the values were from bytes at most.
RPY_API float rpy_bytes(const float* planes, int64_t n, const float factor[3], const float term[3], uint8_t* out);
// Every output map of the network for a picture of its own size, then one of them: channels, height, width; [c][h][w] values
RPY_API int rpy_run(rpy_model*, const rpy_picture*);
RPY_API int rpy_shape(const rpy_model*, int output, int32_t shape[3]);
RPY_API int rpy_output(const rpy_model*, int output, float* out);

// Draws n rows of rpy_detect() into an RGB or BGR picture. ids, cells may be null. lines: text in the upper left corner.
RPY_API int rpy_draw(const rpy_picture*, int n, const float* rows, int points, const int32_t* ids, const char* const* texts, const uint16_t* cells, const int32_t (*size)[2],
                     const float (*place)[4], int lines, const char* const* line);

RPY_API rpy_tracker* rpy_track(float high, float low, float fresh);
RPY_API void rpy_track_end(rpy_tracker*);
// The rows of a frame -> index of the row, number of the object, x0 y0 x1 y1 for every object followed. dt: frames since the last call.
RPY_API int rpy_follow(rpy_tracker*, const float* rows, int n, int columns, float dt, float (*out)[6]);

// A video, an address, /dev/video0 or pi. fps: of a camera; gives back what the source has. The picture of rpy_next() stays until the next call.
RPY_API rpy_video* rpy_play(const char* name, int w, int h, double* fps);
RPY_API void rpy_stop(rpy_video*);
RPY_API int rpy_next(rpy_video*, rpy_picture* picture, double* time, int64_t* number);      // 0 at the end
RPY_API int64_t rpy_copy(const rpy_picture*, uint8_t* memory, rpy_picture* to);              // bytes needed; copies if there is memory
RPY_API int rpy_colours(const rpy_picture*, uint8_t* out, int bgr);                         // as w x h x 3 bytes
#ifdef __cplusplus
}
#endif
