// Copyright (c) Microsoft Corporation.
// Licensed under the MIT license.

#pragma once

namespace cusync {
/*
 * A synchronization policy (SyncPolicy) is a struct of four method:
 * uint32_t waitValue(const dim3& tile, const dim3& grid) returns completed value for the tile
 * uint32_t tileIndex(const dim3& tile, const dim3& grid) returns semaphore index for the tile
 * uint32_t isSync   (const dim3& tile, const dim3& grid) returns if semaphore should be sync for the tile
 * uint32_t postValue(const dim3& tile, const dim3& grid) returns the value of semaphore when tile is processed
 */

/*
 * No Synchronization Policy. A CuStage will not call any methods of this policy.
 */
struct NoSync {
  CUSYNC_DEVICE_HOST
  NoSync() {}

#if (defined(__CUDACC__) || defined(__NVCC__))
  CUSYNC_DEVICE
  uint32_t waitValue(const dim3& tile, const dim3& grid) {return 0;}
  CUSYNC_DEVICE
  uint32_t tileIndex(const dim3& tile, const dim3& grid) {return 0;}
  CUSYNC_DEVICE
  bool isSync   (const dim3& tile, const dim3& grid) {return false;}
  CUSYNC_DEVICE
  uint32_t postValue(const dim3& tile, const dim3& grid) {return 0;}
#endif
};

/*
 * RowSync policy assigns same semaphore for tiles sharing the same row (x index of tile)
 */
template<uint32_t TileM>
struct RowSync {
  //Value to wait on for each row
  uint32_t waitValue_;
  //Value to post when the tile is computed
  uint32_t postValue_;

  /*
   * Default constructor for RowSync initializes wait and post value to 0
   */
  CUSYNC_DEVICE_HOST
  RowSync()  : waitValue_(0), postValue_(0) {}
  
  /*
   * Initializes post value to 1 and wait value to the given value
   */
  RowSync(uint32_t waitValue) : waitValue_(waitValue), postValue_(1) {}

  /*
   * Initializes post value and wait value
   */
  RowSync(uint32_t waitValue, uint32_t postValue) : 
    waitValue_(waitValue), postValue_(postValue) {}

#if (defined(__CUDACC__) || defined(__NVCC__))
  /*
   * Returns the wait value
   */
  CUSYNC_DEVICE
  uint32_t waitValue(const dim3& tile, const dim3& grid) {
    return waitValue_;
  }

  /*
   * Returns the tile index as the x index of tile
   */
  CUSYNC_DEVICE
  uint32_t tileIndex(const dim3& tile, const dim3& grid) {
    return tile.x/TileM;
  }

  /*
   * Returns true only when the tile is the first tile of column,
   * i.e., y index is 0
   */
  CUSYNC_DEVICE
  bool isSync(const dim3& tile, const dim3& grid) {
    return tile.z == 1;
  }

  /*
   * Returns the post value
   */
  CUSYNC_DEVICE
  uint32_t postValue(const dim3& tile, const dim3& grid) {
    return postValue_;
  }
#endif
};

/*
 * TileSync assigns distinct semaphore to each tile
 */
template<typename TileOrder, uint32_t TileM, uint32_t TileN>
struct TileSync {
  uint32_t waitValue_;
  uint32_t postValue_;

  /*
   * Initializes both wait and post value to 1
   */
  CUSYNC_DEVICE_HOST
  TileSync(): waitValue_(1), postValue_(1) {}
  
  /*
   * Initializes both wait and post values to given values
   */
  TileSync(uint32_t waitValue, uint32_t postValue): 
    waitValue_(waitValue), postValue_(postValue) {}

#if (defined(__CUDACC__) || defined(__NVCC__))
  /*
   * Return the wait value
   */
  CUSYNC_DEVICE_HOST
  uint32_t waitValue(const dim3& tile, const dim3& grid) {
    return waitValue_;
  }

  /*
   * Return the post value
   */
  CUSYNC_DEVICE_HOST
  uint32_t postValue(const dim3& tile, const dim3& grid) 
    {return postValue_;}

  /*
   * Return the linear tile index for the grid
   */
  CUSYNC_DEVICE
  constexpr uint32_t tileIndex(const dim3& tile, const dim3& grid) {
    return TileOrder().tileIndex({tile.x/TileM, tile.y/TileN, 0}, grid);
  }

  /*
   * Always synchronize on a tile
   */
  CUSYNC_DEVICE
  bool isSync(const dim3& tile, const dim3& grid) {
    return tile.y%TileN == 0;
  }
#endif
};

/*
 * Synchronizes tiles of 2D Implicit GeMM Convolution for given values of
 * 2D Convolution kernel size (R x S).
 * 
 * The implict GeMM algorithm converts a Conv2D of B input images of size [P, Q, C] 
 * with a kernel matrix of size [R, S] into a GeMM of matrices 
 * [B∗P∗Q, C∗R∗S] x [C∗R∗S, C]. Therefore, a tile {x,y} of the consumer Conv2D
 * synchronizes on the tile {x, y/(R*S)} of its producer Conv2D.
 */
template<typename TileOrder, uint32_t R, uint32_t S, uint32_t TileM, uint32_t TileN>
struct Conv2DTileSync {
  uint32_t waitValue_;
  uint32_t postValue_;

  /*
   * Initializes both wait and post value to 1
   */
  CUSYNC_DEVICE_HOST
  Conv2DTileSync(): waitValue_(1), postValue_(1) {}
  
  /*
   * Initializes both wait and post value to given values
   */
  Conv2DTileSync(uint32_t waitValue, uint32_t postValue): 
    waitValue_(waitValue), postValue_(postValue) {}

#if (defined(__CUDACC__) || defined(__NVCC__))
  /*
   * Returns the wait value 
   */
  CUSYNC_DEVICE
  uint32_t waitValue(const dim3& tile, const dim3& grid) {
    return waitValue_;
  }

  /*
   * Returns the post value 
   */
  CUSYNC_DEVICE
  uint32_t postValue(const dim3& tile, const dim3& grid) 
    {return postValue_;}

  /*
   * Returns the wait value 
   */
  CUSYNC_DEVICE
  uint32_t tileIndex(const dim3& tile, const dim3& grid) {
    return TileOrder().tileIndex({tile.x/TileM, (tile.y/TileN)/(R*S), 0}, grid);
  }

  /*
   * Synchronizes tiles only when it is a multiple of 
   * the conv kernel size
   */
  CUSYNC_DEVICE
  bool isSync(const dim3& tile, const dim3& grid) {
    return (tile.y/TileN) % (R * S) == 0;
  }
#endif
};

/*
 * Experimental row-based policies. These follow the same tile convention as
 * RowSync and TileSync: tile.x is the row offset in elements and tile.y is the
 * column offset in elements (the K offset for a consumer). grid is the producer
 * grid with the horizontal swizzle, so grid.x counts column tiles and grid.y
 * counts row tiles. Wait values are computed from grid, so each producer tile
 * must post exactly once (post value 1). Several producer tiles share one
 * semaphore, so the producer must not use Optimizations::NoAtomicAdd.
 */

/*
 * BatchedRowSync assigns one semaphore to every BatchRows consecutive rows.
 * A consumer tile waits until all producer tiles of its batch of rows are
 * computed. Like RowSync, a consumer waits once in the prologue, so it needs a
 * build without REORDER_TILE_LOADS.
 */
template<uint32_t TileM, uint32_t BatchRows>
struct BatchedRowSync {
  CUSYNC_DEVICE_HOST
  BatchedRowSync() {}

#if (defined(__CUDACC__) || defined(__NVCC__))
  CUSYNC_DEVICE
  uint32_t waitValue(const dim3& tile, const dim3& grid) {
    uint32_t firstRow = (tile.x/TileM/BatchRows) * BatchRows;
    return grid.x * min(BatchRows, grid.y - firstRow);
  }

  CUSYNC_DEVICE
  uint32_t tileIndex(const dim3& tile, const dim3& grid) {
    return tile.x/TileM/BatchRows;
  }

  CUSYNC_DEVICE
  bool isSync(const dim3& tile, const dim3& grid) {
    return tile.z == 1;
  }

  CUSYNC_DEVICE
  uint32_t postValue(const dim3& tile, const dim3& grid) {
    return 1;
  }
#endif
};

/*
 * BatchedRowSync2 gives each of the first FirstRows rows its own semaphore, as
 * RowSync does, and makes all remaining rows share a single semaphore. The
 * first rows can start early while the rest pay for only one semaphore. Needs a
 * build without REORDER_TILE_LOADS.
 */
template<uint32_t TileM, uint32_t FirstRows>
struct BatchedRowSync2 {
  CUSYNC_DEVICE_HOST
  BatchedRowSync2() {}

#if (defined(__CUDACC__) || defined(__NVCC__))
  CUSYNC_DEVICE
  bool canBatch(const dim3& tile) {
    return tile.x/TileM >= FirstRows;
  }

  CUSYNC_DEVICE
  uint32_t waitValue(const dim3& tile, const dim3& grid) {
    if (canBatch(tile))
      return grid.x * (grid.y - FirstRows);
    return grid.x;
  }

  CUSYNC_DEVICE
  uint32_t tileIndex(const dim3& tile, const dim3& grid) {
    if (canBatch(tile))
      return FirstRows;
    return tile.x/TileM;
  }

  CUSYNC_DEVICE
  bool isSync(const dim3& tile, const dim3& grid) {
    return tile.z == 1;
  }

  CUSYNC_DEVICE
  uint32_t postValue(const dim3& tile, const dim3& grid) {
    return 1;
  }
#endif
};

/*
 * TileFirstAndRowSync synchronizes the first FirstRows rows at tile
 * granularity, with TileBatch consecutive column tiles sharing a semaphore,
 * and every other row with one semaphore per row. The first rows start as soon
 * as their first tiles are ready, and later rows, which start later anyway,
 * wait less often. A consumer tile waits before each K chunk, so it needs a
 * build with REORDER_TILE_LOADS.
 */
template<uint32_t TileM, uint32_t TileN, uint32_t FirstRows, uint32_t TileBatch>
struct TileFirstAndRowSync {
  CUSYNC_DEVICE_HOST
  TileFirstAndRowSync() {}

#if (defined(__CUDACC__) || defined(__NVCC__))
  CUSYNC_DEVICE
  bool isTileSync(const dim3& tile) {
    return tile.x/TileM < FirstRows;
  }

  CUSYNC_DEVICE
  uint32_t batchesPerRow(const dim3& grid) {
    return (grid.x + TileBatch - 1)/TileBatch;
  }

  CUSYNC_DEVICE
  uint32_t waitValue(const dim3& tile, const dim3& grid) {
    if (isTileSync(tile)) {
      uint32_t firstCol = (tile.y/TileN/TileBatch) * TileBatch;
      return min(TileBatch, grid.x - firstCol);
    }
    return grid.x;
  }

  CUSYNC_DEVICE
  uint32_t tileIndex(const dim3& tile, const dim3& grid) {
    uint32_t row = tile.x/TileM;
    if (isTileSync(tile))
      return row * batchesPerRow(grid) + tile.y/TileN/TileBatch;
    return FirstRows * batchesPerRow(grid) + (row - FirstRows);
  }

  /*
   * Waits at the start of every producer tile. For a row-synchronized tile,
   * only the first wait blocks; later ones find the row already complete.
   */
  CUSYNC_DEVICE
  bool isSync(const dim3& tile, const dim3& grid) {
    return tile.y%TileN == 0;
  }

  CUSYNC_DEVICE
  uint32_t postValue(const dim3& tile, const dim3& grid) {
    return 1;
  }
#endif
};

#if 0
/*
 * Other experimental sync policies
 */
struct FirstTileSync {
  uint32_t waitValue_;
  uint32_t postValue_;

  __device__ __host__ FirstTileSync(): waitValue_(1), postValue_(1) {}
  __device__ __host__ FirstTileSync(uint32_t waitValue, uint32_t postValue): 
    waitValue_(waitValue), postValue_(postValue) {}
  
  __device__ __host__ uint32_t waitValue(const dim3& tile, const dim3& grid) {
    return waitValue_;
  }

  __device__ __host__ uint32_t postValue(const dim3& tile, const dim3& grid) 
    {return postValue_;}

  __device__ constexpr uint32_t tileIndex(const dim3& tile, const dim3& grid) {
    return (tile.x * grid.y + tile.y);
  }

  __device__ bool isSync(const dim3& tile, const dim3& grid) {
    return tile.y == 0;
  }
};
#endif
}
