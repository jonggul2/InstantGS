// Answers that CUDA gets from the driver and HIP cannot give for a kernel pointer.
#include <cstdlib>

// Blocks of block_threads threads to launch per compute unit. InstantGS sizes its persistent grids as
// units * this. It is a tuning value, not a hardware answer: the default of 2048 threads per unit was the
// fastest on gfx1201, and INSTANTGS_THREADS_PER_UNIT overrides it.
int amdBlocksPerUnit(const int block_threads)
{
	static const int threads_per_unit = [] {
		const char* text = std::getenv("INSTANTGS_THREADS_PER_UNIT");
		const int value = text ? std::atoi(text) : 0;
		return value > 0 ? value : 2048;
	}();
	const int blocks = threads_per_unit / (block_threads > 0 ? block_threads : 1);
	return blocks > 0 ? blocks : 1;
}
