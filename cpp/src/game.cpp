#include "game.hpp"

// The game model itself is in game.hpp (CFB_HD inline functions shared with
// the CUDA program); only the snapshot-reading part lives here.

namespace cfb {

GameParams GameParams::from_meta(const SnapshotMeta& meta) {
    GameParams p;
    p.avg_off = meta.avg_off;
    p.avg_def = meta.avg_def;
    p.home_field = meta.home_field_pts;
    return p;
}

}  // namespace cfb
