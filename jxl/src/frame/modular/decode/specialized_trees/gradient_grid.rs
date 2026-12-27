// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

//! Gradient prediction with a Huffman context selected by two FFV1
//! properties. Only the column depends on the pixel just decoded.

use std::ops::Range;

use super::ModularChannelDecoder;
use crate::bit_reader::BitReader;
use crate::entropy_coding::decode::{Histograms, HuffmanCluster, SymbolReader};
use crate::frame::modular::Predictor;
use crate::frame::modular::predict::{PredictionData, clamped_gradient};
use crate::frame::modular::tree::TreeNode;
use crate::util::box_array;

const LEFT_MINUS_TOPLEFT: u8 = 10;
const TOPLEFT_MINUS_TOP: u8 = 11;
pub(super) const PROPERTIES: u64 = (1 << LEFT_MINUS_TOPLEFT) | (1 << TOPLEFT_MINUS_TOP);

const MIN: i32 = -8;
const MAX: i32 = 7;
const SIDE: usize = (MAX - MIN + 1) as usize;

type Grid<T> = [[T; SIDE]; SIDE];

pub(super) struct GradientGrid<'a>(Box<Grid<HuffmanCluster<'a>>>);

impl<'a> GradientGrid<'a> {
    pub(super) fn new(tree: &[TreeNode], histograms: &'a Histograms) -> Option<Self> {
        // Resolve the table slice and HybridUint config while building the
        // grid to avoid an extra dependent load per pixel.
        let first = histograms.huffman_cluster(0)?;
        let mut grid = box_array([first; SIDE]);
        fill(&mut grid, tree, 0, [0..SIDE, 0..SIDE], &|id| {
            histograms.huffman_cluster(id)
        })?;
        Some(Self(grid))
    }
}

// A split compares the property strictly against val. Clipping to MIN..=MAX
// preserves the outcome exactly for MIN <= val < MAX. Each accepted split
// shrinks one range, bounding the recursion depth by 2 * (SIDE - 1).
fn fill<T: Copy>(
    grid: &mut Grid<T>,
    tree: &[TreeNode],
    node: usize,
    ranges: [Range<usize>; 2],
    cluster: &impl Fn(usize) -> Option<T>,
) -> Option<()> {
    match tree[node] {
        TreeNode::Split {
            property: property @ (LEFT_MINUS_TOPLEFT | TOPLEFT_MINUS_TOP),
            val,
            left,
            right,
        } if (MIN..MAX).contains(&val) => {
            let axis = usize::from(property == TOPLEFT_MINUS_TOP);
            let cut = (val - MIN + 1) as usize;
            if cut <= ranges[axis].start || cut >= ranges[axis].end {
                return None;
            }
            let mut gt = ranges.clone();
            let mut le = ranges;
            gt[axis].start = cut;
            le[axis].end = cut;
            fill(grid, tree, left as usize, gt, cluster)?;
            fill(grid, tree, right as usize, le, cluster)
        }
        TreeNode::Leaf {
            predictor: Predictor::Gradient,
            offset: 0,
            multiplier: 1,
            id,
        } => {
            let entry = cluster(id as usize)?;
            let [columns, rows] = ranges;
            for row in &mut grid[rows] {
                row[columns.clone()].fill(entry);
            }
            Some(())
        }
        _ => None,
    }
}

#[inline(always)]
fn indices(p: PredictionData) -> (usize, usize) {
    let column = p.left.wrapping_sub(p.topleft);
    let row = p.topleft.wrapping_sub(p.top);
    let index = |v: i32| (v.clamp(MIN, MAX) - MIN) as usize;
    (index(row), index(column))
}

impl ModularChannelDecoder for GradientGrid<'_> {
    #[inline(always)]
    fn needs_toptop(&self) -> bool {
        false
    }

    #[inline(always)]
    fn decode_one(
        &mut self,
        p: PredictionData,
        _: (usize, usize),
        reader: &mut SymbolReader,
        br: &mut BitReader,
        histograms: &Histograms,
    ) -> i32 {
        let (row, column) = indices(p);
        let cluster = &self.0[row][column];
        let pred = clamped_gradient(p.left as i64, p.top as i64, p.topleft as i64);
        let residual = reader.read_signed_huffman(histograms, br, cluster);
        residual.wrapping_add(pred as i32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn leaf(id: u32) -> TreeNode {
        TreeNode::Leaf {
            predictor: Predictor::Gradient,
            offset: 0,
            multiplier: 1,
            id,
        }
    }

    // Build one axis from its subtrees in order of increasing property.
    fn axis(nodes: &mut Vec<TreeNode>, cuts: &[i32], property: u8, children: &[u32]) -> u32 {
        let mut left = children[cuts.len()];
        for (&val, &right) in cuts.iter().zip(children).rev() {
            nodes.push(TreeNode::Split {
                property,
                val,
                left,
                right,
            });
            left = nodes.len() as u32 - 1;
        }
        left
    }

    #[test]
    fn grid_matches_signed_splits() {
        for cuts in [&[-5, -1, 0, 4][..], &[-6, -2, -1, 0, 1, 5], &[-8, 6]] {
            let bins = (cuts.len() + 1) as u32;
            let mut nodes: Vec<_> = (0..bins * bins).map(leaf).collect();
            let columns: Vec<_> = (0..bins)
                .map(|x| {
                    let children: Vec<_> = (x * bins..(x + 1) * bins).collect();
                    axis(&mut nodes, cuts, 11, &children)
                })
                .collect();
            let root = axis(&mut nodes, cuts, 10, &columns);
            let mut grid = [[usize::MAX; SIDE]; SIDE];
            fill(&mut grid, &nodes, root as usize, [0..SIDE, 0..SIDE], &Some).unwrap();
            for dx in (-10..=10).chain([i32::MIN, i32::MAX]) {
                for dy in (-10..=10).chain([i32::MIN, i32::MAX]) {
                    let topleft = i32::MAX;
                    let (row, col) = indices(PredictionData {
                        left: topleft.wrapping_add(dx),
                        top: topleft.wrapping_sub(dy),
                        topleft,
                        ..Default::default()
                    });
                    let x = cuts.partition_point(|&c| dx > c);
                    let y = cuts.partition_point(|&c| dy > c);
                    assert_eq!(grid[row][col], x * (cuts.len() + 1) + y);
                }
            }
        }
    }

    #[test]
    fn incompatible_trees_fall_back() {
        let mut grid = [[0; SIDE]; SIDE];
        for (property, val) in [(10, -9), (11, 7), (9, 0), (12, 0)] {
            let nodes = [
                TreeNode::Split {
                    property,
                    val,
                    left: 1,
                    right: 2,
                },
                leaf(1),
                leaf(0),
            ];
            assert!(fill(&mut grid, &nodes, 0, [0..SIDE, 0..SIDE], &Some).is_none());
        }
        for (predictor, offset, multiplier) in [
            (Predictor::West, 0, 1),
            (Predictor::Gradient, 1, 1),
            (Predictor::Gradient, 0, 2),
        ] {
            let tree = [TreeNode::Leaf {
                predictor,
                offset,
                multiplier,
                id: 0,
            }];
            assert!(fill(&mut grid, &tree, 0, [0..SIDE, 0..SIDE], &Some).is_none());
        }
    }
}
