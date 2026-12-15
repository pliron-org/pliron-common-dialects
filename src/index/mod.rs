// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-common-dialects contributors

//! Index type and operations

pub mod attributes;
pub mod ops;
#[cfg(feature = "llvm")]
pub mod to_llvm;
pub mod types;
