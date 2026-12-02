#undef NDEBUG

#include "../src/native_optimizer_cursor.h"

#include <cassert>

int main() {
    NativeOptimizerCursor cursor;
    assert(cursor.committed_step == 0 && cursor.accepts_legacy(0, 1, 0, 1));
    assert(!cursor.accepts_legacy(0, 2, 0, 1));
    assert(cursor.check_slot(1, 2, 0) == VKSPLAT_SESSION_OK);
    assert(cursor.check_slot(2, 2, 0) == VKSPLAT_SESSION_BAD_STATE);
    assert(cursor.check_slot(0, 2, 1) == VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR);
    cursor.commit(1, 1, 7);
    assert(cursor.committed_step == 1 && cursor.last_optimized_slot == 1);
    assert(cursor.check_snapshot(7, 7, 1) == VKSPLAT_SESSION_OK);
    assert(cursor.check_snapshot(7, 8, 1) == VKSPLAT_SESSION_STALE_GENERATION);
    assert(cursor.check_snapshot(7, 7, 2) == VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR);
    assert(cursor.check_snapshot(8, 8, 1) == VKSPLAT_SESSION_BAD_STATE);
    assert(cursor.check_slot(1, 2, 0) == VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR);
    assert(cursor.check_slot(1, 2, 1) == VKSPLAT_SESSION_OK);
    assert(cursor.check_slot(0, 2, 1) == VKSPLAT_SESSION_OK);
    cursor.commit(0, 1, 7);
    assert(cursor.committed_step == 2 && cursor.last_optimized_slot == 0);
    assert(!cursor.accepts_legacy(1, 2, 1, 3));
    assert(cursor.check_slot(1, 3, 2) == VKSPLAT_SESSION_OK);
    cursor.commit(1, 1, 7);
    assert(cursor.committed_step == 3 && cursor.last_optimized_slot == 1);
    assert(!cursor.accepts_legacy(1, 3, 1, 4));
    assert(cursor.accepts_legacy(2, 3, 2, 4));
    cursor.commit(2, 2, 8);
    assert(cursor.committed_step == 4 && cursor.last_optimized_slot == 2);
    assert(!cursor.accepts_legacy(2, 3, 2, 5));

    // A general step before a birth does not settle that append's Adam boundary.
    cursor.commit(3, 2, 8);
    assert(cursor.last_optimized_slot == 3 && cursor.last_optimized_append_slot == 2);
    assert(cursor.check_snapshot(8, 8, 5) == VKSPLAT_SESSION_OK);
    assert(cursor.check_snapshot(8, 8, 4) == VKSPLAT_SESSION_STALE_OPTIMIZER_CURSOR);
    assert(cursor.check_snapshot(9, 9, 5) == VKSPLAT_SESSION_BAD_STATE);
    assert(cursor.accepts_legacy(3, 4, 3, 6));

    assert(!isMeasuredOptimizerMap({-1, -1}, 2, 2));
    assert(isMeasuredOptimizerMap({-1, -1, 3, 3}, 2, 4));
    assert(!isMeasuredOptimizerMap({-1, 3, 3}, 2, 3));
    assert(!isMeasuredOptimizerMap({-1, -1, 1008}, 2, 3));
    assert(!isMeasuredOptimizerMap({-1, -1, 3}, 2, 4));
    assert(!isMeasuredOptimizerMap({3}, 0, 1));
}
