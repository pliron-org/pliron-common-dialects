// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-common-dialects contributors

//! Arith dialect defintion.

pub mod ops;
#[cfg(feature = "llvm")]
pub mod to_llvm;
