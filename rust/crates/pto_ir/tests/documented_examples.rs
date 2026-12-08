// Copyright (c) PyPTO Contributors.
// This program is free software, you can redistribute it and/or modify it under the terms and conditions of
// CANN Open Software License Agreement Version 2.0 (the "License").
// Refer to the License for details. You may not use this file except in compliance with the License.
// THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
// INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
// See LICENSE in the root of the software repository for the full text of the License.
// -----------------------------------------------------------------------------------------------------------
//! Every example in `docs/en/dev/rust/index.md`, run as a test.
//!
//! The documentation rule asks that examples in the docs actually compile and run.
//! A Markdown fence cannot be compiled, so the fences and this file are kept in step
//! by hand: when one changes, change the other. It is cheap insurance against the
//! failure this crate's own history records -- text that parses, is never executed,
//! and is wrong.

use pto_ir::{compatible, ChunkLoop, Covering, Reduce, Scalar, Ty, Unary, Value};

/// "A covering, and the loop over it".
#[test]
fn a_covering_refuses_a_chunking_that_does_not_tile_its_width() {
    let covering = Covering::new(8192, 4096).expect("4096 tiles 8192");
    assert_eq!(covering.iters(), 2);
    assert_eq!(covering.offset(1), 4096);

    let lines = ChunkLoop::new(covering).wrap(&["%x = pto.tload".to_string()]);
    assert!(lines.iter().any(|l| l.contains("pto.tload")), "{lines:?}");

    // Five thousand does not tile eight thousand one hundred and ninety-two, and
    // there is no partial last chunk in this model.
    assert!(Covering::new(8192, 5000).is_none());
}

/// "Operand types".
#[test]
fn a_tile_reports_its_physical_and_logical_extents() {
    let t = Ty::tile(1, 4096, "f32");
    let _v = Value::new("%x", t.clone());
    assert_eq!(t.shape(), Some((1, 4096)));
    assert_eq!(t.logical_shape(), Some((1, 4096)));
    assert!(compatible(&t, &Ty::tile(1, 4096, "f32")));
}

/// "Checked constructors", including the refusal the prose describes.
#[test]
fn the_documented_constructors_enforce_the_documented_relations() {
    let src = Value::new("%a", Ty::tile(1, 7168, "f32"));
    let tmp = Value::new("%t", Ty::tile(1, 7168, "f32"));
    let dst = Value::new("%d", Ty::tile(1, 1, "f32"));
    let op = Reduce::new("pto.trowsum", src, tmp, dst).expect("a well-formed row sum");
    assert!(op.render().contains("pto.trowsum"), "{}", op.render());

    let undersized = Reduce::new(
        "pto.trowsum",
        Value::new("%a", Ty::tile(1, 64, "f32")),
        Value::new("%t", Ty::tile(1, 1, "f32")),
        Value::new("%d", Ty::tile(1, 1, "f32")),
    );
    assert!(undersized.is_err());

    // The table's two remaining rows: source and destination must be compatible.
    assert!(Unary::new(
        "pto.texp",
        Value::new("%a", Ty::tile(1, 8, "f32")),
        Value::new("%o", Ty::tile(1, 16, "f32")),
    )
    .is_err());
    assert!(Scalar::new(
        "pto.tadds",
        Value::new("%a", Ty::tile(1, 8, "f32")),
        "1.0",
        "f32",
        Value::new("%o", Ty::tile(1, 16, "f32")),
    )
    .is_err());
}
