// SPDX-License-Identifier: Apache-2.0
// Copyright (c) The pliron-common-dialects contributors

//! Attribute interfaces for undefined values.

use pliron::{attribute::Attribute, context::Context, derive::attr_interface, result::Result};

/// An attribute that may hold a poison value.
#[attr_interface]
pub trait PoisonAttrInterface {
    /// Is this attribute a poison value?
    fn is_poison(&self) -> bool {
        true
    }

    fn verify(_attr: &dyn Attribute, _ctx: &Context) -> Result<()>
    where
        Self: Sized,
    {
        Ok(())
    }
}

#[cfg(feature = "llvm")]
#[pliron::derive::attr_interface_impl]
impl PoisonAttrInterface for pliron_llvm::attributes::PoisonAttr {}
