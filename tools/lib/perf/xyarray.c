// SPDX-License-Identifier: GPL-2.0
#include <internal/xyarray.h>
#include <linux/zalloc.h>
#include <stdlib.h>
#include <string.h>

struct xyarray *xyarray__new(int xlen, int ylen, size_t entry_size)
{
	size_t row_size, entries, bytes;
	struct xyarray *xy;

	if (xlen < 0 || ylen < 0 ||
	    __builtin_mul_overflow(ylen, entry_size, &row_size) ||
	    __builtin_mul_overflow(xlen, ylen, &entries) ||
	    __builtin_mul_overflow(xlen, row_size, &bytes) ||
	    __builtin_add_overflow(bytes, sizeof(*xy), &bytes))
		return NULL;

	xy = zalloc(bytes);

	if (xy != NULL) {
		xy->entry_size = entry_size;
		xy->row_size   = row_size;
		xy->entries    = entries;
		xy->max_x      = xlen;
		xy->max_y      = ylen;
	}

	return xy;
}

void xyarray__reset(struct xyarray *xy)
{
	size_t n = xy->entries * xy->entry_size;

	memset(xy->contents, 0, n);
}

void xyarray__delete(struct xyarray *xy)
{
	free(xy);
}
