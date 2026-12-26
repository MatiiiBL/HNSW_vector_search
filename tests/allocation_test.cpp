// How much HnswIndex allocates, counted by replacing the global operator new. A test program of
// its own, so the replacement affects no other test. Counts, unlike timings, are the same on every
// run, so a test can bound them tightly.

#include <gtest/gtest.h>

// ASan and TSan bring an operator new of their own, which this must not displace: under them, the
// tests are skipped. (VECDEX_SANITIZE comes from CMake; the tsan preset only sets compiler flags.)
#if defined(VECDEX_SANITIZE) || defined(__SANITIZE_THREAD__)
#define VECDEX_SANITIZED
#elif defined(__has_feature)
#if __has_feature(thread_sanitizer)
#define VECDEX_SANITIZED
#endif
#endif

#ifndef VECDEX_SANITIZED

#include <cstddef>
#include <cstdlib>
#include <new>
#include <random>
#include <vector>

#include "vecdex/hnsw.hpp"
#include "vecdex/matrix.hpp"

// NOLINTBEGIN(*-avoid-non-const-global-variables,*-no-malloc,*-owning-memory): a replacement for
// operator new has nothing but globals to count in and malloc to call.
namespace {

// Plain integers: these tests allocate on one thread only.
std::size_t allocations = 0;
std::size_t allocated_bytes = 0;

}  // namespace

// noinline: once GCC inlines one of the pair but not the other, it reports a mismatched new and
// delete.
[[gnu::noinline]] void* operator new(std::size_t size) {
    ++allocations;
    allocated_bytes += size;
    if (void* p = std::malloc(size)) {
        return p;
    }
    throw std::bad_alloc();
}
[[gnu::noinline]] void operator delete(void* p) noexcept {
    std::free(p);
}
[[gnu::noinline]] void operator delete(void* p, std::size_t /*size*/) noexcept {
    std::free(p);
}
// NOLINTEND(*-avoid-non-const-global-variables,*-no-malloc,*-owning-memory)

namespace {

using vecdex::HnswIndex;
using vecdex::HnswParams;
using vecdex::Matrix;
using vecdex::MatrixView;
using vecdex::Metric;

Matrix<float> random_matrix(std::size_t rows, std::size_t dim) {
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> uniform(-1.0F, 1.0F);
    Matrix<float> m(rows, dim);
    for (float& v : m.data()) {
        v = uniform(rng);
    }
    return m;
}

// Vectors often arrive a few at a time, and Python's add_items has no other way to add one. Each
// call must not copy the whole index to make room, or n small batches cost O(n^2). When it did,
// the one-row batches below allocated 300 times what adding the same vectors one by one does.
TEST(Allocation, ManySmallBatchesAllocateLikeSingleAdds) {
    constexpr std::size_t kDim = 128;
    const Matrix<float> base = random_matrix(2000, kDim);
    const HnswParams params{.M = 4, .ef_construction = 8};

    HnswIndex one_by_one(kDim, Metric::L2, params);
    allocated_bytes = 0;
    for (std::size_t r = 0; r < base.rows(); ++r) {
        one_by_one.add(base.row(r));
    }
    const std::size_t expected = allocated_bytes;

    for (const std::size_t batch : {1U, 10U}) {
        HnswIndex batched(kDim, Metric::L2, params);
        allocated_bytes = 0;
        for (std::size_t r = 0; r < base.rows(); r += batch) {
            batched.add(MatrixView<float>(base.data().subspan(r * kDim, batch * kDim), kDim));
        }
        EXPECT_EQ(batched.size(), base.rows());
        EXPECT_LE(allocated_bytes, 2 * expected) << "batches of " << batch;
    }
}

// The other side of the same choice: a bulk load knows its size, so it gets exactly the memory it
// needs, in one allocation, with no copies along the way and no spare capacity at the end.
TEST(Allocation, BulkLoadAllocatesItsVectorsOnce) {
    const Matrix<float> base = random_matrix(2000, 1024);  // big vectors: they dominate the bytes
    HnswIndex index(base.dim(), Metric::L2, {.M = 4, .ef_construction = 8});
    allocated_bytes = 0;
    index.add(base);
    EXPECT_LE(allocated_bytes, base.data().size_bytes() * 5 / 4);
}

// The README's claim: a warm L2 search allocates only the vector it returns, and a cosine search
// also a copy of the query, to normalize it.
TEST(Allocation, WarmSearchAllocatesOnlyItsResult) {
    const Matrix<float> base = random_matrix(1000, 16);
    for (const Metric metric : {Metric::L2, Metric::InnerProduct, Metric::Cosine}) {
        HnswIndex index(base.dim(), metric, {.M = 8, .ef_construction = 32});
        index.add(base);
        (void)index.search(base.row(0), 10, 64);  // warm-up: the scratch memory grows to fit
        allocations = 0;
        const auto found = index.search(base.row(0), 10, 64);
        EXPECT_EQ(allocations, metric == Metric::Cosine ? 2U : 1U)
            << "metric " << static_cast<int>(metric);
        EXPECT_EQ(found.size(), 10U);
    }
}

}  // namespace

#else

TEST(Allocation, NeedsABuildWithoutSanitizers) {
    GTEST_SKIP() << "ASan and TSan replace operator new themselves";
}

#endif
