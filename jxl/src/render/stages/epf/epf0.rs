// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use jxl_simd::{F32SimdVec, SimdMask, simd_function};

use crate::features::epf::SigmaSource;
use crate::render::stages::epf::common::{SigmaRow, get_sigma, prepare_sad_mul_storage};
use crate::render::{Channels, ChannelsMut, ErasedLocalState, RenderPipelineInOutStage};
use crate::util::sync::{Arc, RwLock};
use crate::{BLOCK_DIM, MIN_SIGMA};

/// 5x5 plus-shaped kernel with 5 SADs per pixel (3x3 plus-shaped). So this makes this filter a 7x7 filter.
pub struct Epf0Stage {
    /// Multiplier for sigma in pass 0
    sigma_scale: f32,
    /// (inverse) multiplier for sigma on borders
    border_sad_mul: f32,
    channel_scale: [f32; 3],
    sigma: Arc<RwLock<SigmaSource>>,
}

impl std::fmt::Display for Epf0Stage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "EPF stage 0 with sigma scale: {}, border_sad_mul: {}",
            self.sigma_scale, self.border_sad_mul
        )
    }
}

impl Epf0Stage {
    pub fn new(
        sigma_scale: f32,
        border_sad_mul: f32,
        channel_scale: [f32; 3],
        sigma: Arc<RwLock<SigmaSource>>,
    ) -> Self {
        Self {
            sigma,
            sigma_scale,
            channel_scale,
            border_sad_mul,
        }
    }
}

// One allocation holds five rows of six undirected point-difference fields.
// Advancing changes the ring origin and overwrites only the new bottom row.
#[derive(Default)]
struct Epf0TileCache {
    data: Vec<f32>,
    first_row: usize,
    last_position: Option<(usize, usize)>,
    last_width: usize,
}

// Each horizontal tile retains its own vertical history.
#[derive(Default)]
struct Epf0Cache {
    tiles: Vec<Epf0TileCache>,
    last_position: Option<(usize, usize)>,
    last_width: usize,
}

simd_function!(
    epf0_process_row_chunk_dispatch,
    d: D,
    fn epf0_process_row_chunk_simd(
    stage: &Epf0Stage,
    pos: (usize, usize),
    xsize: usize,
    input_rows: &Channels<f32>,
    output_rows: &mut ChannelsMut<f32>,
    cache: &mut Epf0TileCache,
    previous_row: bool,
) {
    let (xpos, ypos) = pos;
    assert_eq!(input_rows.len(), 3);
    assert_eq!(output_rows.len(), 3);
    let (input_x, input_y, input_b) = (&input_rows[0], &input_rows[1], &input_rows[2]);
    let (output_x, output_y, output_b) = output_rows.split_first_3_mut();
    let (out_x, out_y, out_b) = (&mut output_x[0], &mut output_y[0], &mut output_b[0]);

    let sigma = stage.sigma.try_read().unwrap();
    let row_sigma = sigma.row(ypos / BLOCK_DIM);

    const { assert!(D::F32Vec::LEN <= 16) };

    if xsize == 0 { return; }
    let pixels = xsize.div_ceil(D::F32Vec::LEN) * D::F32Vec::LEN;
    let all_disabled = match row_sigma {
        SigmaRow::Constant(sigma) => sigma < MIN_SIGMA,
        SigmaRow::Variable(row) => row[xpos / BLOCK_DIM..=(xpos + pixels - 1) / BLOCK_DIM]
            .iter().all(|&sigma| sigma < MIN_SIGMA),
    };
    if all_disabled {
        // No differences are produced for this tile. A later active row must
        // refill its history before reusing any cached values.
        cache.last_position = None;
        out_x[..pixels].copy_from_slice(&input_x[3][3..3 + pixels]);
        out_y[..pixels].copy_from_slice(&input_y[3][3..3 + pixels]);
        out_b[..pixels].copy_from_slice(&input_b[3][3..3 + pixels]);
        return;
    }

    let sm = stage.sigma_scale * 1.65;
    let bsm = sm * stage.border_sad_mul;
    let sad_mul_storage = prepare_sad_mul_storage(xpos, ypos, sm, bsm);
    let sad_mul_0 = D::F32Vec::load(d, &sad_mul_storage[0..]);

    let scale_x = D::F32Vec::splat(d, stage.channel_scale[0]);
    let scale_y = D::F32Vec::splat(d, stage.channel_scale[1]);
    let scale_b = D::F32Vec::splat(d, stage.channel_scale[2]);
    let one = D::F32Vec::splat(d, 1.0);
    let zero = D::F32Vec::splat(d, 0.0);
    let min_sigma = D::F32Vec::splat(d, MIN_SIGMA);


    let consecutive = previous_row
        && cache.last_position == ypos.checked_sub(1).map(|y| (xpos, y))
        && cache.last_width == xsize
        && cache.data.len() == (pixels + 4) * 30;
    cache.last_position = Some(pos);
    cache.last_width = xsize;
    let stride = pixels + 4;
    if consecutive {
        cache.first_row = (cache.first_row + 1) % 5;
    } else {
        cache.first_row = 0;
        cache.data.resize(stride * 30, 0.0);
    }
    // Combining channels before the five-point sum enables spatial reuse.
    // This deliberately changes floating-point rounding from channel-first SADs.
    // Retain five point-distance rows and compute one new row per consecutive call.
    for row in (if consecutive { 4 } else { 0 })..5 {
        macro_rules! point_distances {
            ($id:literal, $dy:literal, $dx:literal, $base:literal, $extra:literal) => {{
                let center_row = row;
                let other_row = (center_row as isize + $dy) as usize;
                let offset = (((cache.first_row + row) % 5) * 6 + $id) * stride;
                let target = &mut cache.data[offset..offset + stride];
                let mut compute = |k: usize| {
                    let center = k + $base;
                    let other = (center as isize + $dx) as usize;
                    // SAFETY: each direction's base and halo keep both input
                    // ranges within the SIMD-padded width plus the six border
                    // pixels. Rows stay in 0..7, and cache rows have pixels+4
                    // elements. The final overlapping vector ends at len.
                    unsafe {
                        let dx = (D::F32Vec::load(d, input_x[center_row].get_unchecked(center..))
                            - D::F32Vec::load(d, input_x[other_row].get_unchecked(other..))).abs();
                        let dy = (D::F32Vec::load(d, input_y[center_row].get_unchecked(center..))
                            - D::F32Vec::load(d, input_y[other_row].get_unchecked(other..))).abs();
                        let db = (D::F32Vec::load(d, input_b[center_row].get_unchecked(center..))
                            - D::F32Vec::load(d, input_b[other_row].get_unchecked(other..))).abs();
                        let distance = scale_b.mul_add(db, scale_y.mul_add(dy, dx * scale_x));
                        distance.store(target.get_unchecked_mut(k..));
                    }
                };
                let len = pixels + $extra;
                for k in (0..=(len - D::F32Vec::LEN)).step_by(D::F32Vec::LEN) { compute(k); }
                if !len.is_multiple_of(D::F32Vec::LEN) { compute(len - D::F32Vec::LEN); }
            }};
        }
        // (field, dy, dx, first input column, horizontal halo size).
        // Opposite directions read these fields at the other endpoint.
        point_distances!(0, 0, 1, 1, 3);
        point_distances!(1, 0, 2, 0, 4);
        point_distances!(2, 1, -1, 2, 3);
        point_distances!(3, 1, 0, 2, 2);
        point_distances!(4, 1, 1, 1, 3);
        point_distances!(5, 2, 0, 2, 2);
    }
    // Resolve the ring outside the pixel loop.
    let cache_rows: [&[f32]; 5] = std::array::from_fn(|row| {
        &cache.data[((cache.first_row + row) % 5) * 6 * stride..]
    });
    macro_rules! cached_sad {
        ($id:literal, $row:literal, $off:literal, $x:expr) => {{
            D::F32Vec::load(d, cache_rows[$row - 1].get_unchecked($id * stride + $x + $off..))
            + D::F32Vec::load(d, cache_rows[$row].get_unchecked($id * stride + $x + $off - 1..))
            + D::F32Vec::load(d, cache_rows[$row].get_unchecked($id * stride + $x + $off..))
            + D::F32Vec::load(d, cache_rows[$row].get_unchecked($id * stride + $x + $off + 1..))
            + D::F32Vec::load(d, cache_rows[$row + 1].get_unchecked($id * stride + $x + $off..))
        }};
    }

    for x in (0..xsize).step_by(D::F32Vec::LEN) {
        let sigma = get_sigma(d, x + xpos, row_sigma);
        let sad_mul = if D::F32Vec::LEN >= 8 {
            sad_mul_0
        } else {
            // SAFETY: sad_mul_storage has size at least 8 + D::F32Vec::LEN.
            unsafe { D::F32Vec::load(d, sad_mul_storage.get_unchecked(x % 8..)) }
        };

        let sigma_mask = min_sigma.gt(sigma);
        if sigma_mask.all() {
            // SAFETY: input and output rows have sufficient length for x + D::F32Vec::LEN.
            unsafe {
                D::F32Vec::load(d, input_x[3].get_unchecked(3 + x..)).store(out_x.get_unchecked_mut(x..));
                D::F32Vec::load(d, input_y[3].get_unchecked(3 + x..)).store(out_y.get_unchecked_mut(x..));
                D::F32Vec::load(d, input_b[3].get_unchecked(3 + x..)).store(out_b.get_unchecked_mut(x..));
            }
            continue;
        }

        let inv_sigma = sigma * sad_mul;

        // SAFETY: input rows have at least xsize + 6 elements due to BORDER=(3, 3), and output rows have at least xsize elements.
        unsafe {
            let x_cc = D::F32Vec::load(d, input_x[3].get_unchecked(3 + x..));
            let y_cc = D::F32Vec::load(d, input_y[3].get_unchecked(3 + x..));
            let b_cc = D::F32Vec::load(d, input_b[3].get_unchecked(3 + x..));

            let mut w_acc = one;
            let mut x_acc = x_cc;
            let mut y_acc = y_cc;
            let mut b_acc = b_cc;

            // --- Group 1: Vertical neighbors (0, 2, 9, 11) ---
            {
                let sad0 = cached_sad!(5, 1, 1, x);
                let sad2 = cached_sad!(3, 2, 1, x);
                let sad9 = cached_sad!(3, 3, 1, x);
                let sad11 = cached_sad!(5, 3, 1, x);

                let w0 = sad0.mul_add(inv_sigma, one).max(zero);
                let w2 = sad2.mul_add(inv_sigma, one).max(zero);
                let w9 = sad9.mul_add(inv_sigma, one).max(zero);
                let w11 = sad11.mul_add(inv_sigma, one).max(zero);
                w_acc += w0 + w2 + w9 + w11;

                macro_rules! accumulate_grp1 {
                    ($input_c:expr, $acc:ident) => {
                        let p31 = D::F32Vec::load(d, $input_c[1].get_unchecked(3 + x..));
                        let p32 = D::F32Vec::load(d, $input_c[2].get_unchecked(3 + x..));
                        let p34 = D::F32Vec::load(d, $input_c[4].get_unchecked(3 + x..));
                        let p35 = D::F32Vec::load(d, $input_c[5].get_unchecked(3 + x..));
                        $acc = p31.mul_add(
                            w0,
                            p32.mul_add(w2, p34.mul_add(w9, p35.mul_add(w11, $acc))),
                        );
                    };
                }

                accumulate_grp1!(input_x, x_acc);
                accumulate_grp1!(input_y, y_acc);
                accumulate_grp1!(input_b, b_acc);
            }

            // --- Group 2: Horizontal neighbors (4, 5, 6, 7) ---
            {
                let sad4 = cached_sad!(1, 3, 1, x);
                let sad5 = cached_sad!(0, 3, 1, x);
                let sad6 = cached_sad!(0, 3, 2, x);
                let sad7 = cached_sad!(1, 3, 3, x);

                let w4 = sad4.mul_add(inv_sigma, one).max(zero);
                let w5 = sad5.mul_add(inv_sigma, one).max(zero);
                let w6 = sad6.mul_add(inv_sigma, one).max(zero);
                let w7 = sad7.mul_add(inv_sigma, one).max(zero);
                w_acc += w4 + w5 + w6 + w7;

                macro_rules! accumulate_grp2 {
                    ($input_c:expr, $acc:ident) => {
                        let p13 = D::F32Vec::load(d, $input_c[3].get_unchecked(1 + x..));
                        let p23 = D::F32Vec::load(d, $input_c[3].get_unchecked(2 + x..));
                        let p43 = D::F32Vec::load(d, $input_c[3].get_unchecked(4 + x..));
                        let p53 = D::F32Vec::load(d, $input_c[3].get_unchecked(5 + x..));
                        $acc = p13.mul_add(
                            w4,
                            p23.mul_add(w5, p43.mul_add(w6, p53.mul_add(w7, $acc))),
                        );
                    };
                }

                accumulate_grp2!(input_x, x_acc);
                accumulate_grp2!(input_y, y_acc);
                accumulate_grp2!(input_b, b_acc);
            }

            // --- Group 3: Diagonal neighbors (1, 3, 8, 10) ---
            {
                let sad1 = cached_sad!(4, 2, 1, x);
                let sad3 = cached_sad!(2, 2, 2, x);
                let sad8 = cached_sad!(2, 3, 1, x);
                let sad10 = cached_sad!(4, 3, 2, x);

                let w1 = sad1.mul_add(inv_sigma, one).max(zero);
                let w3 = sad3.mul_add(inv_sigma, one).max(zero);
                let w8 = sad8.mul_add(inv_sigma, one).max(zero);
                let w10 = sad10.mul_add(inv_sigma, one).max(zero);
                w_acc += w1 + w3 + w8 + w10;

                macro_rules! accumulate_grp3 {
                    ($input_c:expr, $acc:ident) => {
                        let p22 = D::F32Vec::load(d, $input_c[2].get_unchecked(2 + x..));
                        let p42 = D::F32Vec::load(d, $input_c[2].get_unchecked(4 + x..));
                        let p24 = D::F32Vec::load(d, $input_c[4].get_unchecked(2 + x..));
                        let p44 = D::F32Vec::load(d, $input_c[4].get_unchecked(4 + x..));
                        $acc = p22.mul_add(
                            w1,
                            p42.mul_add(w3, p24.mul_add(w8, p44.mul_add(w10, $acc))),
                        );
                    };
                }

                accumulate_grp3!(input_x, x_acc);
                accumulate_grp3!(input_y, y_acc);
                accumulate_grp3!(input_b, b_acc);
            }

            let inv_w = one / w_acc;
            let x_out = sigma_mask.if_then_else_f32(x_cc, x_acc * inv_w);
            let y_out = sigma_mask.if_then_else_f32(y_cc, y_acc * inv_w);
            let b_out = sigma_mask.if_then_else_f32(b_cc, b_acc * inv_w);
            x_out.store(out_x.get_unchecked_mut(x..));
            y_out.store(out_y.get_unchecked_mut(x..));
            b_out.store(out_b.get_unchecked_mut(x..));
        }
    }
});

impl RenderPipelineInOutStage for Epf0Stage {
    type InputT = f32;
    type OutputT = f32;
    const SHIFT: (u8, u8) = (0, 0);
    const BORDER: (u8, u8) = (3, 3);

    fn init_local_state(&self) -> crate::error::Result<Option<Box<ErasedLocalState>>> {
        Ok(Some(Box::new(Epf0Cache::default())))
    }

    fn uses_channel(&self, c: usize) -> bool {
        c < 3
    }

    fn process_row_chunk(
        &self,
        (xpos, ypos): (usize, usize),
        xsize: usize,
        input_rows: &Channels<f32>,
        output_rows: &mut ChannelsMut<f32>,
        state: Option<&mut ErasedLocalState>,
        previous_row: bool,
    ) {
        // Multiple of every supported SIMD width and the eight-pixel sigma block.
        const TILE_WIDTH: usize = 128;
        assert_eq!(input_rows.len(), 3);
        assert_eq!(output_rows.len(), 3);
        if xsize == 0 {
            return;
        }
        let mut fallback = Epf0Cache::default();
        let cache = state
            .map(|s| s.downcast_mut::<Epf0Cache>().unwrap())
            .unwrap_or(&mut fallback);
        let consecutive = previous_row
            && cache.last_position == ypos.checked_sub(1).map(|y| (xpos, y))
            && cache.last_width == xsize;
        cache.last_position = Some((xpos, ypos));
        cache.last_width = xsize;
        cache
            .tiles
            .resize_with(xsize.div_ceil(TILE_WIDTH), Epf0TileCache::default);
        if xsize <= TILE_WIDTH {
            epf0_process_row_chunk_dispatch(
                self,
                (xpos, ypos),
                xsize,
                input_rows,
                output_rows,
                &mut cache.tiles[0],
                consecutive,
            );
            return;
        }
        // Retain the original input border and SIMD padding in each view.
        // Full tiles write exactly TILE_WIDTH pixels; only the last may pad.
        for (tile, start) in (0..xsize).step_by(TILE_WIDTH).enumerate() {
            let width = (xsize - start).min(TILE_WIDTH);
            let input = Channels::new(
                input_rows
                    .row_data
                    .iter()
                    .map(|row| &row[start..])
                    .collect(),
                3,
                7,
            );
            let mut output = ChannelsMut::new(
                output_rows
                    .row_data
                    .iter_mut()
                    .map(|row| &mut row[start..])
                    .collect(),
                3,
                1,
            );
            epf0_process_row_chunk_dispatch(
                self,
                (xpos + start, ypos),
                width,
                &input,
                &mut output,
                &mut cache.tiles[tile],
                consecutive,
            );
        }
    }
}
