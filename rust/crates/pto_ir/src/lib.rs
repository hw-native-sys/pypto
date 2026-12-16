// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
//! A TYPED PTO emission core.
//!
//! The emitter has always built `Vec<String>`, so the type system stopped at the
//! boundary and every semantic invariant had to be re-checked by hand or by a gate
//! that read the text back afterwards. That is how a chunk loop with the wrong
//! bounds shipped: it was a string, it parsed, and nothing asked whether it covered
//! its width.
//!
//! This crate is the start of the fix: values that CANNOT be constructed in a
//! violating state, and a renderer that turns them into the same text the emitter
//! already writes.
//!
//! Stage 1 covers the chunk loop, which is where the defect was. The renderer is
//! deliberately byte-for-byte identical to the string emission so a converted site
//! can be proved equivalent before it is trusted.
//!
//! # How to convert a site
//!
//! The recipe, written down because each of its three steps was learned by getting it
//! wrong at least once:
//!
//! 1. **Clone every `String` operand.** They are moved into `Value::new`, and the
//!    surrounding emission usually reads them again. This has cost a build three
//!    times.
//! 2. **Pass the types the site actually has, not a recomputed common one.** Passing
//!    one type three times satisfies every constructor trivially and enforces
//!    nothing; the sites worth converting are the ones whose types are derived
//!    independently.
//! 3. **Make the control SEMANTIC.** Corrupt `v_col`, `rows` or `dtype` -- not the
//!    text of a type. `compatible` compares logical shape and dtype, so appending a
//!    character changes nothing and the "control" passes without testing the check.
//!
//! Then: build, run the corpus byte-identity gates, and confirm the control fires. A
//! conversion that cannot be proved byte-identical in its own commit should not be
//! made, which is also why this is done one site at a time rather than as a rewrite.
//!
//! # What must NOT be converted
//!
//! `pto.tmov` is the op that deliberately moves a tile BETWEEN memory locations and
//! layouts -- cube L1 into L0A, an accumulator into a vector tile. Requiring
//! `compatible` there is exactly backwards, and a batch of eight such patches had to
//! be thrown away for that reason. The same test applies to `tcvt` (changes dtype by
//! design) and `trowexpand`/`tcolexpand` (change shape by design): an op whose purpose
//! is to bridge two types cannot be checked by a constructor that requires one.
//!
//! # What a constructor must state
//!
//! The invariant the string emitter left implicit. Three have been corrected by the
//! corpus after looking obviously right: a row reduction keeps the LOGICAL row count
//! (`v_row`, not `rows`, because those tiles are physically padded), a store's view
//! need not equal its tile (one kernel pads deliberately, one truncated by bug -- so
//! `Store` is NOT adopted), and a col-major reduce tile legitimately bridges into a
//! row-major vector tile of the same logical shape.

/// A 1-D extent that a loop must tile exactly.
///
/// The type exists so that "covers the width with no tail" is a property of the
/// CONSTRUCTION and not of a later check: there is no way to make a `Covering` that
/// does not multiply out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Covering {
    width: u32,
    chunk: u32,
}

impl Covering {
    /// `Some` only when `chunk` divides `width` and is non-zero.
    ///
    /// A tail would need an epilogue that the emission does not have, so a
    /// non-dividing chunk is not a warning here -- it is unrepresentable.
    pub fn new(width: u32, chunk: u32) -> Option<Self> {
        if chunk == 0 || !width.is_multiple_of(chunk) {
            return None;
        }
        Some(Self { width, chunk })
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn chunk(&self) -> u32 {
        self.chunk
    }

    /// Iterations, exact by construction.
    pub fn iters(&self) -> u32 {
        self.width / self.chunk
    }

    /// The offset of iteration `i`, in elements.
    pub fn offset(&self, i: u32) -> u32 {
        i * self.chunk
    }
}

/// One emitted PTO operation: a name, its operand spellings, and nothing else.
///
/// The point is not the fields; it is that a rendered op goes through
/// [`Op::render`], so the shape of the text is written once. The typed tile values
/// this will eventually carry are the next stage; what matters now is that the
/// emission path has a place to put them.
#[derive(Clone, Debug)]
pub struct Op {
    name: String,
    args: String,
}

impl Op {
    pub fn new(name: impl Into<String>, args: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            args: args.into(),
        }
    }

    /// `<indent><ssa> = <name> <args>`.
    ///
    /// ONE assignment token. The format string used to carry a literal `=` AND a
    /// placeholder fed `"="`, so every SSA op rendered through this public API came out
    /// as `%x = = pto.tload ...` -- invalid in both MLIR and PTO. None of the crate's
    /// tests called `render`, which is why text that no assembler accepts survived in a
    /// crate whose whole claim is that the shape of the emission is written once. The
    /// test below asserts the WHOLE string: a `contains` of the mnemonic passed while
    /// the separator was doubled.
    pub fn render(&self, ssa: &str, indent: usize) -> String {
        format!("{}{} = {}", " ".repeat(indent), ssa, self.text())
    }

    fn text(&self) -> String {
        if self.args.is_empty() {
            self.name.clone()
        } else {
            format!("{} {}", self.name, self.args)
        }
    }
}

/// A chunk loop over a [`Covering`], rendered as `scf.for` with a one-step count
/// bound and an offset of `index * chunk`.
///
/// The arithmetic lives here and nowhere else: a caller holds a `Covering`, which
/// cannot exist unless the chunks close the width, and this renders the only loop
/// shape that walks it.
#[derive(Clone, Debug)]
pub struct ChunkLoop {
    covering: Covering,
}

impl ChunkLoop {
    pub fn new(covering: Covering) -> Self {
        Self { covering }
    }

    /// The prologue: the four constants and the loop header, in the exact form the
    /// string emitter writes, so a converted site is byte-identical.
    pub fn prologue(&self) -> Vec<String> {
        let c = self.covering;
        vec![
            format!("    %n_iters = arith.constant {} : index", c.iters()),
            format!("    %n_chunk = arith.constant {} : index", c.chunk()),
            "    %n_zero = arith.constant 0 : index".to_string(),
            "    %n_one = arith.constant 1 : index".to_string(),
            "    scf.for %n_i = %n_zero to %n_iters step %n_one {".to_string(),
            "      %n_off = arith.muli %n_i, %n_chunk : index".to_string(),
        ]
    }

    pub fn epilogue(&self) -> String {
        "    }".to_string()
    }

    /// Wrap a body: prologue, indented body, epilogue.
    pub fn wrap(&self, body: &[String]) -> Vec<String> {
        let mut out = self.prologue();
        out.extend(body.iter().map(|l| format!("      {l}")));
        out.push(self.epilogue());
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_covering_cannot_be_made_to_leave_a_tail() {
        assert!(Covering::new(12288, 4096).is_some());
        assert!(
            Covering::new(12288, 5000).is_none(),
            "a tail has no epilogue"
        );
        assert!(Covering::new(12288, 0).is_none());
    }

    #[test]
    fn the_iteration_count_and_offsets_close_the_width() {
        let c = Covering::new(12288, 4096).unwrap();
        assert_eq!(c.iters(), 3);
        let offsets: Vec<u32> = (0..c.iters()).map(|i| c.offset(i)).collect();
        assert_eq!(offsets, vec![0, 4096, 8192]);
        // every chunk lands inside the width, and the last one ends exactly at it
        for (i, off) in offsets.iter().enumerate() {
            assert!(off + c.chunk() <= c.width());
            if i + 1 == offsets.len() {
                assert_eq!(off + c.chunk(), c.width());
            }
        }
    }

    #[test]
    fn the_rendered_loop_steps_by_one_over_the_count() {
        let rendered = ChunkLoop::new(Covering::new(12288, 4096).unwrap())
            .prologue()
            .join("\n");
        // the bound is the COUNT and the step is ONE. Stepping by the chunk size over
        // the count runs exactly one iteration -- the defect this type exists for.
        assert!(
            rendered.contains("%n_iters = arith.constant 3 : index"),
            "{rendered}"
        );
        assert!(rendered.contains("to %n_iters step %n_one"), "{rendered}");
        assert!(
            rendered.contains("%n_off = arith.muli %n_i, %n_chunk"),
            "{rendered}"
        );
        assert!(!rendered.contains("step %n_chunk"), "{rendered}");
    }

    #[test]
    fn wrapping_indents_every_body_line_and_closes_the_block() {
        let lines = ChunkLoop::new(Covering::new(8192, 4096).unwrap())
            .wrap(&["%x = pto.tload".to_string()]);
        assert!(lines.iter().any(|l| l == "      %x = pto.tload"));
        assert_eq!(lines.last().unwrap(), "    }");
        assert_eq!(lines.iter().filter(|l| l.contains("scf.for")).count(), 1);
    }
}

/// A PTO operand type, as far as emission needs to distinguish them.
///
/// `Tile` carries the extents because that is what the emitter gets wrong: a tile
/// allocated at one width and rendered in an op at another type-checks in text and
/// fails in the IR. `Raw` is the escape hatch for shapes not modelled yet, and it is
/// deliberately explicit so the un-modelled surface is countable.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Ty {
    Tile { rows: u32, cols: u32, dtype: String },
    Raw(String),
}

/// The outer type name a PTO spelling declares: `!pto.tile_buf<...>` -> `tile_buf`.
///
/// A SUBSTRING TEST IS NOT A TYPE TEST. The scratch check first shipped as
/// `contains("tile_buf")`, which accepts `!pto.multi_tile_buf<!pto.tile_buf<...>,
/// count=2>` -- the outer name ENDS with the inner one. The shape and dtype helpers
/// then read the NESTED tile's metadata, so every later check passed while the operand
/// was the wrong kind, and the renderer emitted the whole multi-buffer as the scratch.
fn outer_type_name(s: &str) -> Option<&str> {
    let body = s.trim().strip_prefix('!')?;
    let head = &body[..body.find('<').unwrap_or(body.len())];
    Some(head.rsplit('.').next().unwrap_or(head))
}

/// A raw spelling's body, but ONLY when its outer type is a single tile buffer.
///
/// THE CAUSE, NOT ONE SYMPTOM. `shape`, `logical_shape` and `dtype` read `rows=`,
/// `v_col=` and `dtype=` out of raw text with `find`, which happily reads STRAIGHT
/// THROUGH a container: `!pto.multi_tile_buf<!pto.tile_buf<...>, count=2>` answered with
/// the NESTED tile's metadata, so `compatible` passed, every constructor accepted the
/// container as a tile operand, and the renderer emitted the whole multi-buffer. A
/// container is not a tile -- codegen selects a slot out of one with
/// `pto.multi_tile_get` (`src/codegen/pto/pto_codegen.cpp`) before anything reads it.
///
/// The first fix for this rejected the spelling at ONE call site, `Reduce`'s scratch.
/// That left `Binary`'s three operands, `Reduce`'s source and destination and `Store`'s
/// source still reading through it. Refusing in the parsers closes every operand
/// position at once, and keeps the refusal next to the `find` that caused it.
fn raw_tile_body(s: &str) -> Option<&str> {
    (outer_type_name(s)? == "tile_buf").then_some(s)
}

/// The dtype a `!pto.partition_tensor_view<R x C x dtype>` spells.
///
/// `None` for `Ty::Tile`, which is not a view -- see `partition_extents`.
fn partition_dtype(ty: &Ty) -> Option<&str> {
    match ty {
        Ty::Tile { .. } => None,
        Ty::Raw(s) => {
            let at = s.find("partition_tensor_view<")? + "partition_tensor_view<".len();
            let end = s[at..].find('>')? + at;
            // `splitn`, NOT `split`. The third field is the DTYPE, and PTO spells the
            // packed four-bit types `!pto.f4E2M1x2` / `!pto.f4E1M2x2`
            // (`DataTypeToMLIR`, `src/codegen/pto/pto_type_utils.cpp`). Splitting on
            // every `x` cut that to `!pto.f4E2M1`, so a matching packed-FP4 store was
            // refused as a dtype mismatch even though both sides spelled the same type.
            s[at..end].splitn(3, 'x').nth(2)
        }
    }
}

/// Whether a spelling declares an accumulator tile.
///
/// Only `Ty::Raw` can: `Ty::Tile`'s renderer hardcodes `loc=vec`.
fn is_acc(ty: &Ty) -> bool {
    matches!(ty, Ty::Raw(s) if s.contains("loc=acc"))
}

/// What a `name=` field in a raw type spelling says about one extent.
///
/// THREE states, not two. A field can be ABSENT -- the spelling predates the
/// valid-shape fields, so the allocation extent is the only extent there is -- or
/// PRESENT AND DYNAMIC (`v_col=?`), where the extent exists and is chosen at runtime,
/// so nothing static follows from it. Collapsing those two into one `None` is what let
/// a dynamic valid width be read as its allocation width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Extent {
    Known(u32),
    Dynamic,
    Absent,
}

/// Reads `name=` out of a raw type spelling.
///
/// `rows=` cannot match inside `v_row=` and `cols=` cannot match inside `v_col=` --
/// neither is a substring of the other -- so a plain `find` is safe for both pairs.
fn read_extent(s: &str, name: &str) -> Extent {
    let Some(at) = s.find(name) else {
        return Extent::Absent;
    };
    let digits: String = s[at + name.len()..]
        .chars()
        .take_while(|c| c.is_ascii_digit())
        .collect();
    match digits.parse() {
        Ok(n) => Extent::Known(n),
        // Present, but not a number: `?` for a runtime extent, or a spelling this
        // parser does not model. Both are unknown; neither is absent.
        Err(_) => Extent::Dynamic,
    }
}

impl Ty {
    pub fn tile(rows: u32, cols: u32, dtype: &str) -> Self {
        Ty::Tile {
            rows,
            cols,
            dtype: dtype.to_string(),
        }
    }

    /// The extents, when the type has them.
    /// The extents, when they can be recovered.
    ///
    /// `Raw` PARSES them out of the type text rather than refusing, because the
    /// emitter still spells several tile flavours the typed model does not cover --
    /// a row-reduce tile is `col_major` with `v_col=1`, and its renderer is not the
    /// same one as a vector tile's. Reading `rows=` / `cols=` out of the string keeps
    /// the shape check working on real emissions while the migration is in progress;
    /// returning `None` for every raw type would make every converted site fail to
    /// build, which is a check that cannot be adopted.
    pub fn shape(&self) -> Option<(u32, u32)> {
        match self {
            Ty::Tile { rows, cols, .. } => Some((*rows, *cols)),
            Ty::Raw(s) => match (
                read_extent(raw_tile_body(s)?, "rows="),
                read_extent(raw_tile_body(s)?, "cols="),
            ) {
                (Extent::Known(r), Extent::Known(c)) => Some((r, c)),
                _ => None,
            },
        }
    }

    /// The LOGICAL extents: `v_row`/`v_col` when present, else `rows`/`cols`.
    ///
    /// A row-reduce tile is declared `rows=8, v_row=1` -- physically eight lanes,
    /// logically one row -- so comparing physical rows against a 1-row source says
    /// the reduction loses rows when it does not. The padded form is the whole point
    /// of those types.
    pub fn logical_shape(&self) -> Option<(u32, u32)> {
        match self {
            Ty::Tile { rows, cols, .. } => Some((*rows, *cols)),
            Ty::Raw(s) => {
                let s = raw_tile_body(s)?;
                // AN ABSENT FIELD FALLS BACK; A DYNAMIC ONE DOES NOT.
                //
                // `v_col=?` is a valid extent decided at RUNTIME, not a missing field
                // (`src/codegen/pto/pto_type_utils.cpp` spells the `?`). Reading it as
                // absent and falling back to `cols=` reported a logical width of 64 for a
                // tile whose real width might be 32, and `compatible` then accepted it
                // against a static 64-column tile. Unknown has to stay unknown: with
                // `None`, `compatible` falls back to structural equality, so a dynamic
                // tile matches only an identically spelled one -- conservative, and the
                // only answer available without the runtime value.
                let logical = |valid: &str, alloc: &str| -> Option<u32> {
                    match read_extent(s, valid) {
                        Extent::Known(n) => Some(n),
                        Extent::Dynamic => None,
                        Extent::Absent => match read_extent(s, alloc) {
                            Extent::Known(n) => Some(n),
                            _ => None,
                        },
                    }
                };
                Some((logical("v_row=", "rows=")?, logical("v_col=", "cols=")?))
            }
        }
    }

    /// The element dtype, recovered from the text for a raw type.
    ///
    /// This used to return `None` for every `Raw`, which made `compatible`'s dtype
    /// branch fall through to `true` -- so the dtype half of the check was INERT on
    /// every converted site, since all of them pass `Ty::Raw`. A control that changed
    /// `dtype=f32` to `f16` still emitted, which is how it was found.
    pub fn dtype(&self) -> Option<&str> {
        match self {
            Ty::Tile { dtype, .. } => Some(dtype),
            Ty::Raw(s) => {
                let s = raw_tile_body(s)?;
                let at = s.find("dtype=")? + "dtype=".len();
                let end = s[at..].find([',', '>', ' '])? + at;
                Some(&s[at..end])
            }
        }
    }

    pub fn render(&self) -> String {
        match self {
            Ty::Raw(s) => s.clone(),
            Ty::Tile { rows, cols, dtype } => format!(
                "!pto.tile_buf<loc=vec, dtype={dtype}, rows={rows}, cols={cols}, v_row={rows}, \
                 v_col={cols}, blayout=row_major, slayout=none_box, fractal=512, pad=0>"
            ),
        }
    }
}

/// An SSA name with its type.
#[derive(Clone, Debug)]
pub struct Value {
    pub ssa: String,
    pub ty: Ty,
}

impl Value {
    pub fn new(ssa: impl Into<String>, ty: Ty) -> Self {
        Self {
            ssa: ssa.into(),
            ty,
        }
    }
}

/// A binary elementwise PTO op (`pto.tadd`, `pto.tmul`, ...).
///
/// THE POINT: the constructor refuses operands whose types differ, so an op that
/// mixes a 4096-wide tile with a 12288-wide one cannot be built, let alone
/// rendered. The text emitter had no such rule -- it formatted whatever strings it
/// was handed, and the IR caught the mismatch only after emission, if at all.
#[derive(Debug)]
pub struct Binary {
    mnemonic: String,
    lhs: Value,
    rhs: Value,
    out: Value,
}

impl Binary {
    pub fn new(mnemonic: &str, lhs: Value, rhs: Value, out: Value) -> Result<Self, String> {
        if !compatible(&lhs.ty, &rhs.ty) {
            return Err(format!(
                "`{mnemonic}` operands differ: {} is {:?}, {} is {:?}",
                lhs.ssa, lhs.ty, rhs.ssa, rhs.ty
            ));
        }
        if !compatible(&out.ty, &lhs.ty) {
            return Err(format!(
                "`{mnemonic}` writes {:?} into {:?}",
                lhs.ty, out.ty
            ));
        }

        // `tile.div` IS THE ONE ELEMENTWISE BINARY WITH AN EXTRA CONTRACT.
        //
        // It is the only operator that passes `require_tdiv_contract = true` to
        // `DeduceTileOpElementwiseBinaryType` (`src/ir/op/tile_ops/elementwise.cpp`),
        // and that arm demands more than the valid_shape equality every binary needs:
        // one dtype across src0, src1 and dst, drawn from {INT16, INT32, FP16, FP32};
        // equal physical shape RANK; and every PHYSICAL dimension equal.
        //
        // `compatible` compares LOGICAL extents only, by design -- a col-major reduce
        // tile and a row-major vector tile are legal operands for the ops that take
        // them. So two tiles physically 1x8 and 1x16 whose valid widths are both 1x6
        // pass `compatible` and are refused by the IR. For tdiv alone, physical equality
        // has to be stated here as well.
        if mnemonic.ends_with("tdiv") {
            const TDIV_DTYPES: [&str; 4] = ["i16", "i32", "f16", "f32"];
            for v in [&lhs, &rhs, &out] {
                match v.ty.dtype() {
                    Some(d) if TDIV_DTYPES.contains(&d) => {}
                    Some(d) => {
                        return Err(format!(
                            "`{mnemonic}` takes a dtype in {TDIV_DTYPES:?}; {} is {d}",
                            v.ssa
                        ))
                    }
                    None => {
                        return Err(format!(
                            "`{mnemonic}` cannot read the dtype of {} from {:?}, and its contract \
                             restricts the dtype, so an unchecked one is not a pass",
                            v.ssa, v.ty
                        ))
                    }
                }
            }
            let (Some(pl), Some(pr), Some(po)) = (lhs.ty.shape(), rhs.ty.shape(), out.ty.shape())
            else {
                return Err(format!(
                    "`{mnemonic}` needs physical extents on all three operands; got {:?}, {:?} \
                     and {:?}",
                    lhs.ty, rhs.ty, out.ty
                ));
            };
            if pl != pr || pl != po {
                return Err(format!(
                    "`{mnemonic}` mixes physical shapes {pl:?}, {pr:?} and {po:?}: tdiv requires \
                     them equal, not merely the same logical extent"
                ));
            }
        }

        Ok(Self {
            mnemonic: mnemonic.to_string(),
            lhs,
            rhs,
            out,
        })
    }

    /// Renders each operand's OWN type spelling.
    ///
    /// It used to print the left operand's type in all three slots, which was fine
    /// while the constructors required textual equality and wrong the moment the rule
    /// became `compatible`: two spellings of one logical shape (a col-major reduce
    /// tile and a row-major vector tile) are legal operands, and collapsing them
    /// would silently rewrite the emitted type. The renderer is faithful; the CHECK
    /// is what refuses a mismatch.
    pub fn render(&self) -> String {
        format!(
            "{} ins({}, {} : {}, {}) outs({} : {})",
            self.mnemonic,
            self.lhs.ssa,
            self.rhs.ssa,
            self.lhs.ty.render(),
            self.rhs.ty.render(),
            self.out.ssa,
            self.out.ty.render()
        )
    }
}

#[cfg(test)]
mod op_render_tests {
    use super::*;

    /// The whole string, not a `contains`. A `contains("pto.tload")` passed for two
    /// years' worth of `%x = = pto.tload`, which is why this asserts equality.
    #[test]
    fn an_op_renders_with_one_assignment_token() {
        assert_eq!(
            Op::new("tile.add", "a, b").render("%x", 0),
            "%x = tile.add a, b"
        );
        assert_eq!(
            Op::new("pto.tload", "ins(%g : memref<64xf32>)").render("%x", 4),
            "    %x = pto.tload ins(%g : memref<64xf32>)"
        );
    }

    #[test]
    fn an_op_with_no_operands_still_renders_one_token() {
        assert_eq!(
            Op::new("pto.barrier", "").render("%b", 2),
            "  %b = pto.barrier"
        );
    }
}

#[cfg(test)]
mod extent_tests {
    use super::*;

    #[test]
    fn an_absent_valid_extent_falls_back_to_the_allocation() {
        let t = Ty::Raw("!pto.tile_buf<dtype=f32, rows=1, cols=64>".into());
        assert_eq!(t.logical_shape(), Some((1, 64)));
    }

    /// `v_col=?` is a RUNTIME extent. Reading it as 64 let a tile whose real width
    /// could be 32 pass against a static 64-column tile.
    #[test]
    fn a_dynamic_valid_extent_is_unknown_not_the_allocation() {
        let dynamic = Ty::Raw("!pto.tile_buf<dtype=f32, rows=1, cols=64, v_row=1, v_col=?>".into());
        assert_eq!(dynamic.logical_shape(), None);

        let static_64 =
            Ty::Raw("!pto.tile_buf<dtype=f32, rows=1, cols=64, v_row=1, v_col=64>".into());
        assert!(
            !compatible(&dynamic, &static_64),
            "a dynamic valid width must not compare equal to a static one"
        );
        // Unknown falls back to structural equality, so the same spelling still passes.
        assert!(compatible(&dynamic, &dynamic.clone()));
    }

    #[test]
    fn a_dynamic_allocation_extent_is_also_unknown() {
        let t = Ty::Raw("!pto.tile_buf<dtype=f32, rows=?, cols=64>".into());
        assert_eq!(t.shape(), None);
        assert_eq!(t.logical_shape(), None);
    }
}

#[cfg(test)]
mod binary_tests {
    use super::*;

    #[test]
    fn matching_operands_render_as_the_emitter_writes_them() {
        let ty = Ty::tile(1, 4096, "f32");
        let op = Binary::new(
            "pto.tmul",
            Value::new("%a", ty.clone()),
            Value::new("%b", ty.clone()),
            Value::new("%c", ty),
        )
        .unwrap();
        let text = op.render();
        assert!(text.starts_with("pto.tmul ins(%a, %b : !pto.tile_buf<"));
        assert!(text.contains("outs(%c : !pto.tile_buf<"));
        assert_eq!(text.matches("cols=4096").count(), 3, "three operand types");
    }

    #[test]
    fn a_width_mismatch_cannot_be_constructed() {
        // This is the class that made me abandon the first chunking attempt: a tile
        // allocated at the chunk width and rendered at the original.
        let err = Binary::new(
            "pto.tmul",
            Value::new("%a", Ty::tile(1, 4096, "f32")),
            Value::new("%b", Ty::tile(1, 12288, "f32")),
            Value::new("%c", Ty::tile(1, 4096, "f32")),
        )
        .expect_err("mismatched widths must not build");
        assert!(err.contains("differ"), "{err}");
    }

    #[test]
    fn a_dtype_mismatch_cannot_be_constructed() {
        let err = Binary::new(
            "pto.tadd",
            Value::new("%a", Ty::tile(1, 64, "f32")),
            Value::new("%b", Ty::tile(1, 64, "f16")),
            Value::new("%c", Ty::tile(1, 64, "f32")),
        )
        .expect_err("mixed dtypes must not build");
        assert!(err.contains("differ"), "{err}");
    }

    #[test]
    fn an_output_of_the_wrong_shape_cannot_be_constructed() {
        let err = Binary::new(
            "pto.tadd",
            Value::new("%a", Ty::tile(1, 64, "f32")),
            Value::new("%b", Ty::tile(1, 64, "f32")),
            Value::new("%c", Ty::tile(1, 32, "f32")),
        )
        .expect_err("the output shape is checked too");
        assert!(err.contains("writes"), "{err}");
    }
}

/// A scalar-operand PTO op (`pto.tmuls`, `pto.tadds`, ...).
///
/// Same rule as [`Binary`]: the source and destination must agree. The scalar is a
/// literal and carries no type of its own beyond `f32`, which is why it is a `String`
/// here rather than a [`Value`].
#[derive(Debug)]
pub struct Scalar {
    mnemonic: String,
    src: Value,
    scalar: String,
    /// The scalar operand's dtype. NOT always `f32`: the rope arm passes an `f16`
    /// constant and the integer quantize path an `i16` one, so hardcoding f32 here
    /// would have rewritten those ops on conversion.
    scalar_dtype: String,
    out: Value,
}

impl Scalar {
    pub fn new(
        mnemonic: &str,
        src: Value,
        scalar: &str,
        scalar_dtype: &str,
        out: Value,
    ) -> Result<Self, String> {
        if !compatible(&src.ty, &out.ty) {
            return Err(format!(
                "`{mnemonic}` reads {:?} and writes {:?}",
                src.ty, out.ty
            ));
        }
        Ok(Self {
            mnemonic: mnemonic.to_string(),
            src,
            scalar: scalar.to_string(),
            scalar_dtype: scalar_dtype.to_string(),
            out,
        })
    }

    pub fn render(&self) -> String {
        format!(
            "{} ins({}, {} : {}, {}) outs({} : {})",
            self.mnemonic,
            self.src.ssa,
            self.scalar,
            self.src.ty.render(),
            self.scalar_dtype,
            self.out.ssa,
            self.out.ty.render()
        )
    }
}

/// A unary PTO op (`pto.texp`, `pto.tabs`, ...), where every operand shares a type.
#[derive(Debug)]
pub struct Unary {
    mnemonic: String,
    src: Value,
    out: Value,
}

impl Unary {
    pub fn new(mnemonic: &str, src: Value, out: Value) -> Result<Self, String> {
        if !compatible(&src.ty, &out.ty) {
            return Err(format!(
                "`{mnemonic}` reads {:?} and writes {:?}",
                src.ty, out.ty
            ));
        }
        Ok(Self {
            mnemonic: mnemonic.to_string(),
            src,
            out,
        })
    }

    pub fn render(&self) -> String {
        format!(
            "{} ins({} : {}) outs({} : {})",
            self.mnemonic,
            self.src.ssa,
            self.src.ty.render(),
            self.out.ssa,
            self.out.ty.render()
        )
    }
}

#[cfg(test)]
mod scalar_unary_tests {
    use super::*;

    #[test]
    fn a_scalar_op_renders_the_literal_as_f32() {
        let op = Scalar::new(
            "pto.tmuls",
            Value::new("%g", Ty::Raw("T".into())),
            "%c",
            "f32",
            Value::new("%n", Ty::Raw("T".into())),
        )
        .unwrap();
        assert_eq!(op.render(), "pto.tmuls ins(%g, %c : T, f32) outs(%n : T)");
    }

    #[test]
    fn a_scalar_op_across_unequal_types_is_refused() {
        let err = Scalar::new(
            "pto.tadds",
            Value::new("%a", Ty::tile(1, 64, "f32")),
            "%c",
            "f32",
            Value::new("%b", Ty::tile(1, 32, "f32")),
        )
        .expect_err("the shapes differ");
        assert!(err.contains("reads"), "{err}");
    }

    #[test]
    fn a_unary_op_across_unequal_types_is_refused() {
        let err = Unary::new(
            "pto.texp",
            Value::new("%a", Ty::tile(1, 64, "f32")),
            Value::new("%b", Ty::tile(1, 64, "f16")),
        )
        .expect_err("the dtypes differ");
        assert!(err.contains("reads"), "{err}");
    }

    #[test]
    fn a_unary_op_renders_one_type_twice() {
        let op = Unary::new(
            "pto.texp",
            Value::new("%a", Ty::Raw("T".into())),
            Value::new("%b", Ty::Raw("T".into())),
        )
        .unwrap();
        assert_eq!(op.render(), "pto.texp ins(%a : T) outs(%b : T)");
    }
}

/// A row reduction (`pto.trowsum`, `pto.trowmax`, ...): `rows x cols` into one value
/// per row.
///
/// The rule is the SHAPE RELATION, not equality -- a reduction's output is
/// diamond-shaped relative to its input, and that is exactly the relation the text
/// emitter never stated. `dst` must have the same row count and a single column,
/// which is what the row-reduce tile types encode.
#[derive(Debug)]
pub struct Reduce {
    mnemonic: String,
    src: Value,
    tmp: Value,
    dst: Value,
}

impl Reduce {
    pub fn new(mnemonic: &str, src: Value, tmp: Value, dst: Value) -> Result<Self, String> {
        let (Some((srows, scols)), Some((drows, dcols))) =
            (src.ty.logical_shape(), dst.ty.logical_shape())
        else {
            return Err(format!(
                "`{mnemonic}` needs extents on both sides; got {:?} and {:?}",
                src.ty, dst.ty
            ));
        };
        if srows != drows {
            return Err(format!(
                "`{mnemonic}` reduces {srows} rows into {drows}: a row reduction keeps the row count"
            ));
        }
        if dcols != 1 {
            return Err(format!(
                "`{mnemonic}` writes {dcols} columns; a row reduction produces one value per row"
            ));
        }
        if scols < 1 {
            return Err(format!("`{mnemonic}` reduces a zero-width row"));
        }
        // THE VALID ROW COUNT IS PART OF THE CONTRACT TOO.
        //
        // `DeduceTileRowReductionType` calls `CheckReductionInputNonEmpty`
        // (`src/ir/op/type_inference.cpp`), which requires a non-empty VALID region on
        // EVERY axis, not just the reduced one. Only the zero-column case was checked
        // here, so a source with allocation rows=8 but `v_row=0` passed: the row counts
        // matched (both zero), the output was 0x1, and the emitted reduction consumed an
        // empty region, which the backend kernels assert on.
        if srows < 1 {
            return Err(format!(
                "`{mnemonic}` reduces {srows} valid rows: the input's valid region is empty on \
                 an axis the reduction keeps, and the backend requires a non-empty valid extent \
                 on every axis"
            ));
        }

        // THE SCRATCH IS AN OPERAND, NOT A COMMENT.
        //
        // It used to be discarded with `let _ = tmp;` and then rendered anyway, so a 1x1
        // scratch against a 1x64 source built and emitted. `DeduceTileRowReductionType`
        // (`src/ir/op/tile_ops/reduction.cpp`) rejects that, and says why in its own
        // words: "An undersized scratch tile compiles but produces silently incorrect
        // results". Its four conditions are a tile, the input's dtype, the input's rank,
        // and at least the input's extent in EVERY dimension; all four registered row
        // reductions spell the contract as "Same-dtype scratch tile at least as large as
        // the input".
        //
        // A tile, first. `Ty::Raw` is text, and carrying `rows=`/`cols=` does not make a
        // tile buffer, while the IR's check is `As<TileType>`, which no other operand
        // kind satisfies.
        if let Ty::Raw(spelling) = &tmp.ty {
            if outer_type_name(spelling) != Some("tile_buf") {
                return Err(format!(
                    "`{mnemonic}` needs a tile as scratch; {} is spelled {spelling}",
                    tmp.ssa
                ));
            }
        }
        // PHYSICAL extents, not logical. The C++ check reads `shape_`, the allocation,
        // because the instruction writes the whole scratch buffer and not just the valid
        // window. Rank needs no separate check here: `Ty::shape` is a pair for every
        // variant, so this model is two-dimensional by construction.
        let (Some((sprows, spcols)), Some((tprows, tpcols))) = (src.ty.shape(), tmp.ty.shape())
        else {
            return Err(format!(
                "`{mnemonic}` needs physical extents on its source and scratch; got {:?} and {:?}",
                src.ty, tmp.ty
            ));
        };
        if tprows < sprows || tpcols < spcols {
            return Err(format!(
                "`{mnemonic}` reduces a {sprows}x{spcols} source through a {tprows}x{tpcols} \
                 scratch: the scratch must be at least the source in every dimension, and an \
                 undersized one is silently wrong on device rather than refused"
            ));
        }

        // ONE dtype across all three operands.
        //
        // Every row reduction PTO spells -- `trowsum`, `trowmax`, `trowmin`, `trowprod`
        // (`src/backend/ascend/pto_ops_shared.cpp`) -- preserves the element type: the IR
        // deduces the result as `out_dtype.value_or(tile_type->dtype_)`, and only
        // argmax/argmin override it. Those have no `trow*` mnemonic at all, so they
        // cannot reach this constructor, and an f32 source into an f16 destination has no
        // legal spelling here.
        //
        // An UNKNOWN dtype is refused rather than waved through. `compatible` does wave
        // one through, deliberately, because tightening it would break converted sites
        // that pass `Ty::Raw`; `Reduce` has no converted sites yet, and this crate has
        // already been bitten once by a dtype check that was inert on every site it ran
        // on (see `Ty::dtype`). Admitting an unknown here would rebuild that.
        let named = [
            ("source", &src.ty, &src.ssa),
            ("scratch", &tmp.ty, &tmp.ssa),
            ("destination", &dst.ty, &dst.ssa),
        ];
        let mut dtypes = Vec::with_capacity(3);
        for (role, ty, ssa) in named {
            match ty.dtype() {
                Some(d) => dtypes.push((role, d)),
                None => {
                    return Err(format!(
                        "`{mnemonic}` cannot read the {role} dtype of {ssa} from {ty:?}; a row \
                         reduction preserves the element type, so an unchecked one is not a pass"
                    ))
                }
            }
        }
        let (_, want) = dtypes[0];
        for (role, got) in &dtypes[1..] {
            if *got != want {
                return Err(format!(
                    "`{mnemonic}` reads {want} and spells its {role} {got}: a row reduction \
                     preserves the element type"
                ));
            }
        }

        // `trowmin` CARRIES A DTYPE RESTRICTION THE OTHER ROW REDUCTIONS DO NOT.
        //
        // `tile.row_min` additionally checks `IsPtoRowMinDtype`
        // (`src/ir/op/tile_ops/reduction.cpp`), which admits only INT16, INT32, FP16 and
        // FP32. `tile.row_sum`, `tile.row_max` and `tile.row_prod` have no such check, so
        // the restriction belongs to this mnemonic alone -- agreement across the three
        // operands is not enough, and bf16 used to build and render here.
        if mnemonic.ends_with("trowmin") {
            const TROWMIN_DTYPES: [&str; 4] = ["i16", "i32", "f16", "f32"];
            if !TROWMIN_DTYPES.contains(&want) {
                return Err(format!(
                    "`{mnemonic}` takes a dtype in {TROWMIN_DTYPES:?}; the row reduction \
                     preserves {want}, which the TROWMIN instruction does not accept"
                ));
            }
        }

        Ok(Self {
            mnemonic: mnemonic.to_string(),
            src,
            tmp,
            dst,
        })
    }

    pub fn render(&self) -> String {
        format!(
            "{} ins({}, {} : {}, {}) outs({} : {})",
            self.mnemonic,
            self.src.ssa,
            self.tmp.ssa,
            self.src.ty.render(),
            // THE SCRATCH HAS ITS OWN TYPE. It used to print the source's twice, and a
            // live site (rms_norm's trowsum) allocates scratch at HALF the source
            // width, so the conversion would have emitted a type the kernel does not
            // allocate -- wrong, and byte-different from what the corpus pins.
            self.tmp.ty.render(),
            self.dst.ssa,
            self.dst.ty.render()
        )
    }
}

#[cfg(test)]
mod reduce_tests {
    use super::*;

    fn v(name: &str, rows: u32, cols: u32) -> Value {
        Value::new(name, Ty::tile(rows, cols, "f32"))
    }

    #[test]
    fn a_row_reduction_keeps_the_row_count_and_yields_one_column() {
        let op = Reduce::new(
            "pto.trowsum",
            v("%a", 1, 7168),
            v("%t", 1, 7168),
            v("%d", 1, 1),
        )
        .unwrap();
        assert!(op.render().contains("outs(%d : "));
    }

    #[test]
    fn an_output_with_more_than_one_column_is_refused() {
        let err = Reduce::new("pto.trowsum", v("%a", 1, 64), v("%t", 1, 64), v("%d", 1, 8))
            .expect_err("a row reduction cannot produce eight columns");
        assert!(err.contains("one value per row"), "{err}");
    }

    #[test]
    fn losing_rows_is_refused() {
        let err = Reduce::new("pto.trowsum", v("%a", 8, 64), v("%t", 8, 64), v("%d", 1, 1))
            .expect_err("rows cannot disappear");
        assert!(err.contains("keeps the row count"), "{err}");
    }

    /// The IR's words: "an undersized scratch tile compiles but produces silently
    /// incorrect results". This used to build and render the 1x1 scratch type.
    #[test]
    fn an_undersized_scratch_is_refused() {
        let err = Reduce::new("pto.trowsum", v("%a", 1, 64), v("%t", 1, 1), v("%d", 1, 1))
            .expect_err("a 1x1 scratch cannot serve a 1x64 reduction");
        assert!(err.contains("at least the source"), "{err}");
    }

    #[test]
    fn a_scratch_larger_than_the_source_is_accepted() {
        Reduce::new(
            "pto.trowsum",
            v("%a", 1, 64),
            v("%t", 1, 128),
            v("%d", 1, 1),
        )
        .expect("padding the scratch up is what tensor-to-tile lowering does");
    }

    #[test]
    fn a_scratch_that_is_not_a_tile_is_refused() {
        let not_a_tile = Value::new("%t", Ty::Raw("!pto.partition_tensor_view<1x64xf32>".into()));
        let err = Reduce::new("pto.trowsum", v("%a", 1, 64), not_a_tile, v("%d", 1, 1))
            .expect_err("a partition view is not scratch");
        assert!(err.contains("needs a tile as scratch"), "{err}");
    }

    /// `tile.row_sum` deduces its result as the INPUT dtype; only argmax/argmin
    /// override it, and neither has a `trow*` mnemonic.
    #[test]
    fn a_row_reduction_cannot_change_the_element_type() {
        let err = Reduce::new(
            "pto.trowsum",
            v("%a", 1, 64),
            v("%t", 1, 64),
            Value::new("%d", Ty::tile(1, 1, "f16")),
        )
        .expect_err("f32 in, f16 out has no legal spelling");
        assert!(err.contains("preserves the element type"), "{err}");
    }

    /// `!pto.multi_tile_buf<!pto.tile_buf<...>, count=2>` ENDS with `tile_buf`, so the
    /// first version of this check -- a `contains` -- accepted it, and the shape and
    /// dtype helpers then read the nested tile's metadata.
    #[test]
    fn a_multi_tile_buffer_is_not_a_single_scratch_tile() {
        let multi = Value::new(
            "%t",
            Ty::Raw(
                "!pto.multi_tile_buf<!pto.tile_buf<dtype=f32, rows=1, cols=64>, count=2>".into(),
            ),
        );
        let err = Reduce::new("pto.trowsum", v("%a", 1, 64), multi, v("%d", 1, 1))
            .expect_err("a multi-buffer is not one scratch tile");
        assert!(err.contains("needs a tile as scratch"), "{err}");
    }

    #[test]
    fn a_raw_single_tile_scratch_is_still_accepted() {
        let raw = Value::new(
            "%t",
            Ty::Raw("!pto.tile_buf<dtype=f32, rows=1, cols=64>".into()),
        );
        Reduce::new("pto.trowsum", v("%a", 1, 64), raw, v("%d", 1, 1))
            .expect("the escape hatch must still work for a real tile spelling");
    }

    #[test]
    fn an_unreadable_dtype_is_refused_rather_than_waved_through() {
        let no_dtype = Value::new("%t", Ty::Raw("!pto.tile_buf<rows=1, cols=64>".into()));
        let err = Reduce::new("pto.trowsum", v("%a", 1, 64), no_dtype, v("%d", 1, 1))
            .expect_err("an unchecked dtype is not a pass");
        assert!(err.contains("cannot read the scratch dtype"), "{err}");
    }

    /// `CheckReductionInputNonEmpty` rejects an empty VALID region on EVERY axis. A
    /// source allocated 8 rows with `v_row=0` kept the row counts equal (both zero) and
    /// the columns non-zero, so the previous checks passed an empty reduction.
    #[test]
    fn a_zero_valid_row_count_is_refused() {
        let src = Value::new(
            "%a",
            Ty::Raw("!pto.tile_buf<loc=vec, dtype=f32, rows=8, cols=32, v_row=0, v_col=32>".into()),
        );
        let dst = Value::new(
            "%d",
            Ty::Raw("!pto.tile_buf<loc=vec, dtype=f32, rows=8, cols=1, v_row=0, v_col=1>".into()),
        );
        let err = Reduce::new("pto.trowmax", src, v("%t", 8, 32), dst)
            .expect_err("an empty valid row window has nothing to reduce");
        assert!(err.contains("valid rows"), "{err}");
    }

    /// `tile.row_min` alone checks `IsPtoRowMinDtype` ({INT16, INT32, FP16, FP32}).
    /// Agreeing dtypes are not enough: bf16 used to build and render a TROWMIN.
    #[test]
    fn trowmin_refuses_a_dtype_outside_its_four() {
        let bf16 =
            |name: &str, rows: u32, cols: u32| Value::new(name, Ty::tile(rows, cols, "bf16"));
        let err = Reduce::new(
            "pto.trowmin",
            bf16("%a", 8, 32),
            bf16("%t", 8, 32),
            bf16("%d", 8, 1),
        )
        .expect_err("the TROWMIN instruction has no bf16 form");
        assert!(err.contains("takes a dtype in"), "{err}");

        Reduce::new(
            "pto.trowmin",
            Value::new("%a", Ty::tile(8, 32, "i16")),
            Value::new("%t", Ty::tile(8, 32, "i16")),
            Value::new("%d", Ty::tile(8, 1, "i16")),
        )
        .expect("i16 is in the TROWMIN set");
    }

    /// The restriction belongs to `trowmin` alone: `trowmax` takes the same bf16 operands.
    #[test]
    fn the_trowmin_dtype_restriction_does_not_leak_into_other_row_reductions() {
        let bf16 =
            |name: &str, rows: u32, cols: u32| Value::new(name, Ty::tile(rows, cols, "bf16"));
        Reduce::new(
            "pto.trowmax",
            bf16("%a", 8, 32),
            bf16("%t", 8, 32),
            bf16("%d", 8, 1),
        )
        .expect("only trowmin carries the dtype restriction");
    }
}

/// A tile store: `pto.tstore ins(tile : T) outs(view : PV)`.
///
/// THE RELATION: the partition view's extents must equal the tile's. That is the
/// invariant the chunk port re-derived by rewriting `cols=` in the emitted text, and
/// the one that let a 4480-wide tile be stored through an 8960-wide view. Stating it
/// at construction makes the text rewriting unnecessary rather than merely checked.
#[derive(Debug)]
pub struct Store {
    src: Value,
    dst: Value,
}

/// The extents a `!pto.partition_tensor_view<R x C x dtype>` spells.
fn partition_extents(ty: &Ty) -> Option<(u32, u32)> {
    match ty {
        // A TILE IS NOT A VIEW. This arm used to hand back the tile's own extents, so
        // `Store::new` accepted `Ty::tile(1, 64, "f32")` as a destination and `render`
        // emitted `outs(%dst : !pto.tile_buf<...>)` -- a store into a tile buffer, which
        // is the very operand kind the constructor's own error message says it will not
        // take. A typed API has to be at least as strict as its own diagnostic. A typed
        // partition view is the follow-up; until then only the raw spelling names one.
        Ty::Tile { .. } => None,
        Ty::Raw(s) => {
            let at = s.find("partition_tensor_view<")? + "partition_tensor_view<".len();
            let body: String = s[at..].chars().take_while(|c| *c != '>').collect();
            let mut parts = body.split('x');
            let rows = parts.next()?.parse().ok()?;
            let cols = parts.next()?.parse().ok()?;
            Some((rows, cols))
        }
    }
}

impl Store {
    /// A store into a view that is EXACTLY the tile, or the tile PADDED UP to a block.
    ///
    /// The two cases that made `==` unusable are distinguishable by that second clause.
    /// The q4k unpack stores a 1x12 tile through a 1x16 view because 16 is the row
    /// padded to the block -- legitimate, and the four extra lanes are never written.
    /// The chunk defect stored a 1x4480 tile through a 1x8960 view, and 8960 is not
    /// 4480 rounded to any block. So the rule is: equal, or the tile rounded up.
    pub fn new(src: Value, dst: Value) -> Result<Self, String> {
        let Some((trows, tcols)) = src.ty.logical_shape() else {
            return Err(format!(
                "`pto.tstore` needs a shaped source, got {:?}",
                src.ty
            ));
        };
        let Some((vrows, vcols)) = partition_extents(&dst.ty) else {
            return Err(format!(
                "`pto.tstore` needs a partition view with extents, got {:?}",
                dst.ty
            ));
        };
        // AN ACC SOURCE NARROWS THROUGH THE FIX PIPE, WHICH REACHES FOUR DTYPES.
        //
        // `SupportsAscendAccToGmDtype` (`src/backend/ascend/pto_ops_memory.cpp`) admits
        // INT32/FP32/FP16/BF16 and nothing else. A byte destination is reachable only
        // through `CheckAccWriteback`'s SCALED arm, which needs the quantization operand
        // that `SupportsAscendGmPreQuant` gates -- and this renderer emits a plain
        // `pto.tstore` with no such operand. So an Acc f32 tile into an i8 view is a
        // form the backend refuses outright, and it used to be built and rendered here
        // because `Store::new` read extents and never looked at the dtypes at all.
        //
        // This check sits BEFORE the exact-extent return: matching extents were exactly
        // how the i8 case got through.
        // TSTORE REQUIRES MATCHING ELEMENT TYPES, and the fix-pipe narrowing is the
        // ACCUMULATOR'S EXCEPTION, not a general one.
        //
        // The repository states the base rule in its own words: "TSTORE contract: src
        // dtype must match target dtype" (`src/ir/op/distributed/remote_store.cpp`). The
        // exception is `CubeWritebackSupportsDataType`'s single unscaled conversion, an
        // f32 accumulator narrowed on the way out, and an INT32 accumulator has no
        // unscaled target but itself.
        //
        // The previous revision checked NOTHING for a vector source, on the reasoning
        // that a Vec source bypasses the fix pipe. It does -- but bypassing the fix pipe
        // does not supply an f32-to-i8 conversion, it removes the only thing that could
        // have. So `Ty::tile(16, 16, "f32")` into a `16x16xi8` view built and rendered a
        // plain `pto.tstore` across a dtype boundary with no conversion at all. The test
        // `a_vector_source_is_not_subject_to_the_fix_pipe_rule` asserted that as a
        // SUCCESS, which is the second time in this crate a test of mine pinned a
        // permissive case without checking that the permission exists.
        let Some(sd) = src.ty.dtype() else {
            return Err(format!(
                "`pto.tstore` cannot read the source dtype of {} from {:?}, and the store \
                 contract is stated over both element types",
                src.ssa, src.ty
            ));
        };
        let Some(dd) = partition_dtype(&dst.ty) else {
            return Err(format!(
                "`pto.tstore` cannot read the destination dtype of {}, and the store contract is \
                 stated over both element types",
                dst.ssa
            ));
        };
        if is_acc(&src.ty) {
            // THE RULE IS A PAIR RULE. The first version of this check tested the
            // DESTINATION against {i32, f32, f16, bf16} and ignored the source entirely,
            // which is only half of `CheckAccWriteback`: it needs
            // `SupportsAscendAccToGmDtype(dst)` AND
            // `CubeWritebackSupportsDataType(src, dst)`, and the second is
            //
            //     if (out == accumulator) return true;
            //     return accumulator == FP32 && (out == FP16 || out == BF16);
            //
            // (`src/ir/op/type_inference.cpp`) -- in its own words, "an INT32
            // accumulator has no unscaled target but INT32 itself". So the
            // destination set is necessary and not sufficient: an f32 accumulator into
            // an i32 view, and an i32 accumulator into any float view, are both
            // requantizations needing the scaled path's operand, and the first version
            // of this check accepted both. The test that pinned it accepted them too,
            // which is why neither failed.
            const ACC_TO_GM: [&str; 4] = ["i32", "f32", "f16", "bf16"];
            if !ACC_TO_GM.contains(&dd) {
                return Err(format!(
                    "`pto.tstore` narrows an Acc tile into {dd}: the fix pipe reaches only \
                     {ACC_TO_GM:?}, and a byte destination needs the scaled path's quantization \
                     operand, which this renderer does not emit"
                ));
            }
            let unscaled = dd == sd || (sd == "f32" && (dd == "f16" || dd == "bf16"));
            if !unscaled {
                return Err(format!(
                    "`pto.tstore` writes an Acc {sd} tile into a {dd} view: the unscaled fix-pipe \
                     writeback converts only {sd} -> {sd} and f32 -> f16/bf16, so this one needs \
                     a scale operand that this renderer does not emit"
                ));
            }
        } else if dd != sd {
            return Err(format!(
                "`pto.tstore` writes a {sd} tile into a {dd} view: the store contract requires \
                 matching element types, and only an ACCUMULATOR source may narrow, through the \
                 fix pipe. A vector source bypasses the fix pipe, which removes the conversion \
                 rather than supplying one"
            ));
        }

        // The EXACT case first, so an extent too large to round is still storable
        // through a view that matches it.
        if (trows, tcols) == (vrows, vcols) {
            return Ok(Self { src, dst });
        }
        // Rounding can leave u32: 4_294_967_281 padded to a 16-block is 4_294_967_296,
        // one past `u32::MAX`. Unchecked, that panicked inside a constructor whose
        // contract is to return `Err`, and in a release build it WRAPPED to zero -- so a
        // 1x0 view passed for a 1x4_294_967_281 tile, which is the opposite of the check.
        let padded = |n: u32| -> Option<u32> { n.div_ceil(16).checked_mul(16) };
        let (Some(prows), Some(pcols)) = (padded(trows), padded(tcols)) else {
            return Err(format!(
                "`pto.tstore` cannot round a {trows}x{tcols} tile up to a block: the padded \
                 extent does not fit in u32"
            ));
        };
        let ok = (trows == vrows && vcols == pcols) || (tcols == vcols && vrows == prows);
        if !ok {
            return Err(format!(
                "`pto.tstore` stores a {trows}x{tcols} tile through a {vrows}x{vcols} view, \
                 which is neither the tile nor the tile padded to a block"
            ));
        }
        Ok(Self { src, dst })
    }

    pub fn render(&self) -> String {
        format!(
            "pto.tstore ins({} : {}) outs({} : {})",
            self.src.ssa,
            self.src.ty.render(),
            self.dst.ssa,
            self.dst.ty.render()
        )
    }
}

#[cfg(test)]
mod store_tests {
    use super::*;

    fn pv(rows: u32, cols: u32) -> Ty {
        Ty::Raw(format!("!pto.partition_tensor_view<{rows}x{cols}xf32>"))
    }

    #[test]
    fn a_store_whose_view_matches_the_tile_is_built() {
        let op = Store::new(
            Value::new("%t", Ty::tile(1, 4096, "f32")),
            Value::new("%p", pv(1, 4096)),
        )
        .unwrap();
        assert_eq!(
            op.render(),
            format!(
                "pto.tstore ins(%t : {}) outs(%p : {})",
                Ty::tile(1, 4096, "f32").render(),
                pv(1, 4096).render()
            )
        );
    }

    #[test]
    fn a_tile_stored_through_a_wider_view_is_refused() {
        // The shape the chunk port produced before the fix: a chunk-sized tile stored
        // through the call's un-chunked extent.
        let err = Store::new(
            Value::new("%t", Ty::tile(1, 4480, "f32")),
            Value::new("%p", pv(1, 8960)),
        )
        .expect_err("8960 is not 4480 padded to a block");
        assert!(err.contains("1x4480"), "{err}");
        assert!(err.contains("8960"), "{err}");
    }

    #[test]
    fn a_tile_stored_through_its_block_padded_view_is_accepted() {
        // The q4k unpack: a 1x12 tile into a 1x16 view, where 16 is 12 rounded to 16.
        let op = Store::new(
            Value::new("%t", Ty::tile(1, 12, "f32")),
            Value::new("%p", pv(1, 16)),
        )
        .expect("a block-padded view is legitimate");
        let _ = op.render();
    }
}

/// Whether two types are compatible for an op that moves a tile unchanged.
///
/// LOGICAL SHAPE AND DTYPE, not type text. The text carries layout and padding --
/// `col_major` versus `row_major`, `rows=8, v_row=1` versus `rows=1` -- and the
/// emitter has five sites that deliberately bridge from a col-major reduce tile to a
/// row-major vector tile because ptoas rejects the reverse. Comparing text refuses
/// those by construction; comparing what the op actually requires accepts them.
///
/// What it still refuses is the defect class: 4480 against 8960, or f32 against f16.
pub fn compatible(a: &Ty, b: &Ty) -> bool {
    let shapes = match (a.logical_shape(), b.logical_shape()) {
        (Some(x), Some(y)) => x == y,
        // An unparseable type cannot be checked; do not pretend it passed.
        _ => a == b,
    };
    let dtypes = match (a.dtype(), b.dtype()) {
        (Some(x), Some(y)) => x == y,
        _ => true,
    };
    shapes && dtypes
}

#[cfg(test)]
mod tdiv_tests {
    use super::*;

    fn raw(rows: u32, cols: u32, vcols: u32) -> Ty {
        Ty::Raw(format!(
            "!pto.tile_buf<loc=vec, dtype=f32, rows={rows}, cols={cols}, v_row={rows}, v_col={vcols}>"
        ))
    }

    /// Physically 1x8 against 1x16, both logically 1x6: `compatible` passes them, and
    /// `require_tdiv_contract` in the IR does not.
    #[test]
    fn tdiv_requires_equal_physical_shapes_not_merely_logical_ones() {
        let lhs = Value::new("%a", raw(1, 8, 6));
        let rhs = Value::new("%b", raw(1, 16, 6));
        let out = Value::new("%o", raw(1, 8, 6));
        assert!(
            compatible(&lhs.ty, &rhs.ty),
            "the premise: these pass the general rule"
        );
        let err = Binary::new("pto.tdiv", lhs, rhs, out)
            .expect_err("tdiv needs the physical shapes equal");
        assert!(err.contains("physical shapes"), "{err}");
    }

    #[test]
    fn tdiv_accepts_equal_physical_shapes() {
        Binary::new(
            "pto.tdiv",
            Value::new("%a", raw(1, 8, 6)),
            Value::new("%b", raw(1, 8, 6)),
            Value::new("%o", raw(1, 8, 6)),
        )
        .expect("equal physical and logical extents satisfy the contract");
    }

    #[test]
    fn tdiv_refuses_a_dtype_outside_its_four() {
        let err = Binary::new(
            "pto.tdiv",
            Value::new("%a", Ty::tile(1, 8, "bf16")),
            Value::new("%b", Ty::tile(1, 8, "bf16")),
            Value::new("%o", Ty::tile(1, 8, "bf16")),
        )
        .expect_err("bf16 is not in {i16, i32, f16, f32}");
        assert!(err.contains("takes a dtype in"), "{err}");
    }

    /// The extra contract is tdiv's alone: `tadd` still takes two spellings of one
    /// logical shape, which is what `compatible` exists to allow.
    #[test]
    fn the_extra_contract_does_not_leak_into_other_binaries() {
        Binary::new(
            "pto.tadd",
            Value::new("%a", raw(1, 8, 6)),
            Value::new("%b", raw(1, 16, 6)),
            Value::new("%o", raw(1, 8, 6)),
        )
        .expect("only tdiv carries the physical-shape rule");
        Binary::new(
            "pto.tadd",
            Value::new("%a", Ty::tile(1, 8, "bf16")),
            Value::new("%b", Ty::tile(1, 8, "bf16")),
            Value::new("%o", Ty::tile(1, 8, "bf16")),
        )
        .expect("only tdiv restricts the dtype set");
    }
}

#[cfg(test)]
mod store_destination_tests {
    use super::*;

    fn acc_of(dtype: &str, rows: u32, cols: u32) -> Ty {
        Ty::Raw(format!(
            "!pto.tile_buf<loc=acc, dtype={dtype}, rows={rows}, cols={cols}, v_row={rows}, v_col={cols}>"
        ))
    }
    fn acc(rows: u32, cols: u32) -> Ty {
        acc_of("f32", rows, cols)
    }
    fn view(rows: u32, cols: u32, dtype: &str) -> Ty {
        Ty::Raw(format!("!pto.partition_tensor_view<{rows}x{cols}x{dtype}>"))
    }

    /// The fix pipe narrows an Acc tile into INT32/FP32/FP16/BF16 only; a byte
    /// destination needs a quantization operand this renderer does not emit. Matching
    /// extents were exactly how this got through.
    #[test]
    fn an_acc_tile_cannot_be_stored_into_a_byte_view() {
        let err = Store::new(
            Value::new("%src", acc(16, 16)),
            Value::new("%dst", view(16, 16, "i8")),
        )
        .expect_err("an unquantized Acc-to-INT8 store is refused by the backend");
        assert!(err.contains("fix pipe reaches only"), "{err}");
    }

    /// CORRECTED. This test first asserted that an f32 Acc tile stores through all
    /// four of `SupportsAscendAccToGmDtype`'s dtypes, including i32. That is wrong, and
    /// it passed only because the implementation was wrong in the same way:
    /// `CubeWritebackSupportsDataType` admits the unscaled pair only when the dtypes are
    /// equal, or the accumulator is f32 and the target is f16/bf16. An f32 accumulator
    /// into an i32 view is a quantization and needs the scale operand.
    #[test]
    fn an_f32_acc_tile_stores_unscaled_only_into_f32_f16_and_bf16() {
        for d in ["f32", "f16", "bf16"] {
            Store::new(
                Value::new("%src", acc_of("f32", 16, 16)),
                Value::new("%dst", view(16, 16, d)),
            )
            .unwrap_or_else(|e| panic!("f32 -> {d} is the unscaled narrowing: {e}"));
        }
        let err = Store::new(
            Value::new("%src", acc_of("f32", 16, 16)),
            Value::new("%dst", view(16, 16, "i32")),
        )
        .expect_err("f32 -> i32 is a quantization, not the unscaled narrowing");
        assert!(
            err.contains("needs \na scale operand") || err.contains("scale operand"),
            "{err}"
        );
    }

    /// "An INT32 accumulator has no unscaled target but INT32 itself."
    #[test]
    fn an_i32_acc_tile_stores_unscaled_only_into_i32() {
        Store::new(
            Value::new("%src", acc_of("i32", 16, 16)),
            Value::new("%dst", view(16, 16, "i32")),
        )
        .expect("i32 -> i32 needs no scale");
        for d in ["f32", "f16", "bf16"] {
            Store::new(
                Value::new("%src", acc_of("i32", 16, 16)),
                Value::new("%dst", view(16, 16, d)),
            )
            .unwrap_err();
        }
    }

    /// CORRECTED. This asserted that an f32 VECTOR tile stores into an i8 view, on the
    /// reasoning that a Vec source bypasses the fix pipe. It does -- and bypassing the
    /// fix pipe REMOVES the only thing that could have converted f32 to i8 rather than
    /// supplying one. The base contract is "src dtype must match target dtype"
    /// (`src/ir/op/distributed/remote_store.cpp`); the narrowing is the accumulator's
    /// exception alone. Both halves are pinned here.
    #[test]
    fn a_vector_source_must_match_the_view_dtype_exactly() {
        Store::new(
            Value::new("%src", Ty::tile(16, 16, "f32")),
            Value::new("%dst", view(16, 16, "f32")),
        )
        .expect("matching element types are the base contract");

        // Including f16 and bf16: the narrowing belongs to the ACCUMULATOR, so a vector
        // source does not get it either.
        for d in ["i8", "i32", "f16", "bf16"] {
            let err = Store::new(
                Value::new("%src", Ty::tile(16, 16, "f32")),
                Value::new("%dst", view(16, 16, d)),
            )
            .expect_err("a plain tstore from a vector tile carries no conversion");
            assert!(err.contains("matching element types"), "{d}: {err}");
        }
    }

    /// A DTYPE CAN CONTAIN AN `x`. PTO spells the packed four-bit types
    /// `!pto.f4E2M1x2` / `!pto.f4E1M2x2`, and the view parser used to split the third
    /// field on every `x`, reading `!pto.f4E2M1` on the destination side while the tile
    /// spelled the whole name. A matching packed-FP4 store was then refused as a
    /// mismatch: a false negative introduced by the very check that closes the real one.
    #[test]
    fn a_packed_fp4_dtype_is_read_whole_on_both_sides() {
        Store::new(
            Value::new("%src", Ty::tile(1, 64, "!pto.f4E2M1x2")),
            Value::new("%dst", view(1, 64, "!pto.f4E2M1x2")),
        )
        .expect("the two sides spell the same packed element type");

        let err = Store::new(
            Value::new("%src", Ty::tile(1, 64, "!pto.f4E2M1x2")),
            Value::new("%dst", view(1, 64, "!pto.f4E1M2x2")),
        )
        .expect_err("the two packed spellings are different element types");
        assert!(err.contains("matching element types"), "{err}");
    }

    /// A multi-buffer is a CONTAINER. The parsers used to read straight through it to
    /// the nested tile, so every operand position accepted one.
    #[test]
    fn a_multi_buffer_is_not_a_tile_in_any_operand_position() {
        let container = Ty::Raw(
            "!pto.multi_tile_buf<!pto.tile_buf<loc=vec, dtype=f32, rows=1, cols=64, v_row=1, \
             v_col=64>, count=2>"
                .into(),
        );
        // The parsers refuse it, which is what closes every position at once.
        assert_eq!(container.shape(), None, "shape must not read through");
        assert_eq!(
            container.logical_shape(),
            None,
            "logical_shape must not read through"
        );
        assert_eq!(container.dtype(), None, "dtype must not read through");

        let tile = Ty::tile(1, 64, "f32");
        assert!(
            !compatible(&container, &tile),
            "a container must not compare equal to the tile it holds"
        );
        assert!(Binary::new(
            "pto.tadd",
            Value::new("%a", container.clone()),
            Value::new("%b", tile.clone()),
            Value::new("%o", tile.clone()),
        )
        .is_err());
        assert!(Store::new(
            Value::new("%src", container),
            Value::new("%dst", view(1, 64, "f32")),
        )
        .is_err());
    }

    /// `Store::new`'s own error says it needs a partition view. The extent helper
    /// used to answer for `Ty::Tile` too, so a tile destination built and rendered
    /// `outs(%dst : !pto.tile_buf<...>)`.
    #[test]
    fn a_tile_is_not_a_store_destination() {
        let err = Store::new(
            Value::new("%src", Ty::tile(1, 64, "f32")),
            Value::new("%dst", Ty::tile(1, 64, "f32")),
        )
        .expect_err("a store writes a partition view, not another tile buffer");
        assert!(err.contains("needs a partition view"), "{err}");
    }

    /// 4_294_967_281 rounded up to a 16-block is 4_294_967_296, one past `u32::MAX`:
    /// a panic with overflow checks on, and a wrap to a 1x0 view without them.
    #[test]
    fn an_extent_that_cannot_be_rounded_is_refused_not_wrapped() {
        let err = Store::new(
            Value::new("%src", Ty::tile(1, 4_294_967_281, "f32")),
            Value::new(
                "%dst",
                Ty::Raw("!pto.partition_tensor_view<1x0xf32>".into()),
            ),
        )
        .expect_err("a wrapped padding must not pass as a view");
        assert!(err.contains("does not fit in u32"), "{err}");
    }

    #[test]
    fn an_unroundable_extent_still_stores_through_an_exact_view() {
        Store::new(
            Value::new("%src", Ty::tile(1, 4_294_967_281, "f32")),
            Value::new(
                "%dst",
                Ty::Raw("!pto.partition_tensor_view<1x4294967281xf32>".into()),
            ),
        )
        .expect("an exact view needs no rounding");
    }
}

#[cfg(test)]
mod compatible_tests {
    use super::*;

    #[test]
    fn a_col_major_reduce_tile_matches_a_row_major_vector_tile() {
        // The identity bridge the emitter needs: logically 1x1 either way.
        let cm = Ty::Raw("!pto.tile_buf<loc=vec, dtype=f32, rows=8, cols=1, v_row=1, v_col=1, blayout=col_major>".into());
        let rr = Ty::Raw("!pto.tile_buf<loc=vec, dtype=f32, rows=1, cols=8, v_row=1, v_col=1, blayout=row_major>".into());
        assert!(compatible(&cm, &rr), "same logical 1x1, different spelling");
    }

    #[test]
    fn a_padded_tile_matches_its_unpadded_twin() {
        let padded = Ty::Raw("!pto.tile_buf<dtype=f32, rows=1, cols=8, v_row=1, v_col=6>".into());
        let plain = Ty::Raw("!pto.tile_buf<dtype=f32, rows=1, cols=6, v_row=1, v_col=6>".into());
        assert!(compatible(&padded, &plain));
    }

    #[test]
    fn the_width_mismatch_is_still_refused() {
        assert!(!compatible(
            &Ty::tile(1, 4480, "f32"),
            &Ty::tile(1, 8960, "f32")
        ));
    }

    #[test]
    fn a_dtype_mismatch_is_still_refused() {
        assert!(!compatible(
            &Ty::tile(1, 64, "f32"),
            &Ty::tile(1, 64, "f16")
        ));
    }
}
