// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Copyright (c) 2023 IBM Corp
//
// Author: Dov Murik <dovmurik@linux.ibm.com>

/// Fault injection point for the parttest error-path tests (F0X-75).
///
/// `fault_inject!(Step, v => injected, normal)` evaluates `injected` (with
/// the armed value bound to `v`) when a fault armed at `FaultStep::Step`
/// fires, and `normal` otherwise. Without the `parttest` feature it expands
/// to `normal` alone, so neither the fault state nor the injected branch
/// exists in the build. `fault_inject!(Step @ key, v => injected, normal)`
/// does the same at a step that names what it works on (the target VMSA's
/// GPA for the retire steps), so a fault armed for one target leaves the
/// others alone. `fault_inject!(if cond => injected, normal)` is the same
/// switch on a condition over parttest-only state.
#[cfg(feature = "parttest")]
macro_rules! fault_inject {
    (if $cond:expr => $injected:expr, $normal:expr) => {
        if $cond { $injected } else { $normal }
    };
    ($step:ident @ $key:expr, $v:pat => $injected:expr, $normal:expr) => {
        match crate::protocols::faultinj::fault_hit_at(
            crate::protocols::faultinj::FaultStep::$step,
            $key,
        ) {
            Some($v) => $injected,
            None => $normal,
        }
    };
    ($step:ident, $v:pat => $injected:expr, $normal:expr) => {
        match crate::protocols::faultinj::fault_hit(crate::protocols::faultinj::FaultStep::$step) {
            Some($v) => $injected,
            None => $normal,
        }
    };
}

#[cfg(not(feature = "parttest"))]
macro_rules! fault_inject {
    (if $cond:expr => $injected:expr, $normal:expr) => {
        $normal
    };
    ($step:ident @ $key:expr, $v:pat => $injected:expr, $normal:expr) => {
        $normal
    };
    ($step:ident, $v:pat => $injected:expr, $normal:expr) => {
        $normal
    };
}

pub mod apic;
pub mod attest;
pub mod core;
pub mod errors;
#[cfg(feature = "parttest")]
pub mod faultinj;
#[cfg(feature = "parttest")]
pub mod parttest;
pub mod revoke;
#[cfg(feature = "uefivars")]
pub mod uefivars;
#[cfg(feature = "vtpm")]
pub mod vtpm;
pub mod watchdog;

use cpuarch::vmsa::VMSA;

// SVSM protocols
pub const SVSM_CORE_PROTOCOL: u32 = 0;
pub const SVSM_ATTEST_PROTOCOL: u32 = 1;
pub const SVSM_VTPM_PROTOCOL: u32 = 2;
pub const SVSM_APIC_PROTOCOL: u32 = 3;
pub const SVSM_UEFI_MM_PROTOCOL: u32 = 4;
pub const SVSM_OBSERVABILITY_CONFIGURATION_PROTOCOL: u32 = 5;
/// Partition-isolation test protocol (F0X-78 idea B). Deliberately far from the
/// assigned range so it cannot collide with an upstream protocol id. Behind the
/// `parttest` feature and never present in a shipping build.
#[cfg(feature = "parttest")]
pub const SVSM_PARTTEST_PROTOCOL: u32 = 0xF000;

#[derive(Debug, Default, Clone, Copy)]
pub struct RequestParams {
    sev_features: u64,
    rcx: u64,
    rdx: u64,
    r8: u64,
}

impl RequestParams {
    pub fn from_vmsa(vmsa: &VMSA) -> Self {
        RequestParams {
            sev_features: vmsa.sev_features,
            rcx: vmsa.rcx,
            rdx: vmsa.rdx,
            r8: vmsa.r8,
        }
    }

    pub fn capture(&self, res: &mut RequestOutput) {
        res.rcx = Some(self.rcx);
        res.rdx = Some(self.rdx);
        res.r8 = Some(self.r8);
    }
}

/// Output registers as per the SVSM protocol ABI.
#[derive(Debug, Default, Clone, Copy)]
pub struct RequestOutput {
    rax: Option<u64>,
    rcx: Option<u64>,
    rdx: Option<u64>,
    r8: Option<u64>,
}

impl RequestOutput {
    pub const fn new() -> Self {
        Self {
            rax: None,
            rcx: None,
            rdx: None,
            r8: None,
        }
    }

    pub fn set_rax(&mut self, rax: u64) {
        self.rax = Some(rax);
    }

    pub fn clear(&mut self) {
        *self = Self::new();
    }

    pub fn copy_to_vmsa(&self, vmsa: &mut VMSA) {
        if let Some(val) = self.rax {
            vmsa.rax = val;
        }
        if let Some(val) = self.rcx {
            vmsa.rcx = val;
        }
        if let Some(val) = self.rdx {
            vmsa.rdx = val;
        }
        if let Some(val) = self.r8 {
            vmsa.r8 = val;
        }
    }
}
