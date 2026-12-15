// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Copyright (c) 2022-2023 SUSE LLC
//
// Author: Joerg Roedel <jroedel@suse.de>

use crate::address::{Address, PhysAddr, VirtAddr};
use crate::cpu::apic::{clear_pending_interrupts, use_apic_emulation};
use crate::cpu::msr::rdtsc;
use crate::cpu::percpu::{PERCPU_AREAS, PERCPU_VMSAS, this_cpu};
use crate::cpu::{flush_tlb_global_sync, flush_tlb_global_sync_page};
use crate::error::SvsmError;
use crate::locking::RWLock;
use crate::mm::virtualrange::{VIRT_ALIGN_2M, VIRT_ALIGN_4K};
use crate::mm::{PerCPUMapping, PerCPUPageMappingGuard};
use crate::mm::{valid_phys_region, writable_phys_addr};
#[cfg(feature = "uefivars")]
use crate::protocols::SVSM_UEFI_MM_PROTOCOL;
use crate::protocols::apic::{APIC_PROTOCOL_VERSION_MAX, APIC_PROTOCOL_VERSION_MIN};
use crate::protocols::attest::{ATTEST_PROTOCOL_VERSION_MAX, ATTEST_PROTOCOL_VERSION_MIN};
use crate::protocols::errors::SvsmReqError;
pub(crate) use crate::protocols::revoke::RevokeFailure;
use crate::protocols::revoke::{resolve_target_vmpl, revoke_page_with, revoke_pages_with};
#[cfg(feature = "uefivars")]
use crate::protocols::uefivars::{UEFI_MM_PROTOCOL_VERSION_MAX, UEFI_MM_PROTOCOL_VERSION_MIN};
use crate::protocols::{
    RequestParams, SVSM_APIC_PROTOCOL, SVSM_ATTEST_PROTOCOL, SVSM_CORE_PROTOCOL,
};
#[cfg(feature = "vtpm")]
use crate::protocols::{
    SVSM_VTPM_PROTOCOL,
    vtpm::{VTPM_PROTOCOL_VERSION_MAX, VTPM_PROTOCOL_VERSION_MIN},
};
use crate::requests::SvsmCaa;
use crate::sev::ghcb::{GhcbError, with_current_ghcb};
use crate::sev::utils::{
    PvalidateOp, RMPADJUST_FAIL_INUSE, RMPADJUST_FAULTED, RMPFlags, SevSnpError, pvalidate,
    rmp_adjust_status, rmp_clear_guest_vmsa, rmp_grant_guest_access, rmp_revoke_guest_access,
    rmp_set_guest_vmsa,
};
use crate::sev::vmsa::VMSAControl;
use crate::types::{PAGE_SIZE, PAGE_SIZE_2M, PageSize};
use crate::utils::{MemoryRegion, zero_mem_region};
use cpuarch::vmsa::VMSA;
use zerocopy::{FromBytes, IntoBytes};

const SVSM_REQ_CORE_REMAP_CA: u32 = 0;
const SVSM_REQ_CORE_PVALIDATE: u32 = 1;
const SVSM_REQ_CORE_CREATE_VCPU: u32 = 2;
const SVSM_REQ_CORE_DELETE_VCPU: u32 = 3;
const SVSM_REQ_CORE_DEPOSIT_MEM: u32 = 4;
const SVSM_REQ_CORE_WITHDRAW_MEM: u32 = 5;
const SVSM_REQ_CORE_QUERY_PROTOCOL: u32 = 6;
const SVSM_REQ_CORE_CONFIGURE_VTOM: u32 = 7;

pub const CORE_PROTOCOL_VERSION_MIN: u32 = 1;
pub const CORE_PROTOCOL_VERSION_MAX: u32 = 1;

// This lock prevents races around PVALIDATE and CREATE_VCPU
//
// Without the lock there is a possible attack where the error path of
// core_create_vcpu() could give the guest OS access to a SVSM page.
//
// The PValidate path will take the lock for read, the create_vcpu path takes
// the lock for write.
//
// Anything else in the kernel that changes a guest page's RMP permissions
// races these paths the same way, so it takes the lock for write too. That is
// why it is visible to the rest of the crate.
pub(crate) static PVALIDATE_LOCK: RWLock<()> = RWLock::new(());

#[repr(C, packed)]
#[derive(Copy, Clone, FromBytes, IntoBytes)]
struct PValidateRequest {
    entries: u16,
    next: u16,
    resv: u32,
}

/// # Safety
/// The caller must only call this function on a page that was committed for
/// use as a guest VMSA.
unsafe fn core_create_vcpu_error_restore(paddr: Option<PhysAddr>, vaddr: Option<VirtAddr>) {
    if let Some(v) = vaddr {
        // SAFETY: the caller guarantees the safety of this address.
        if let Err(err) = unsafe { rmp_clear_guest_vmsa(v) } {
            log::error!("Failed to restore page permissions: {err:#?}");
        }
    }
    // In case mappings have been changed
    flush_tlb_global_sync();

    if let Some(p) = paddr {
        // SAFETY: This can only fail if another CPU unregisters our
        // unused VMSA. This is not possible, since unregistration of
        // an unused VMSA only happens in the error path of core_create_vcpu(),
        // with a physical address that only this CPU managed to register.
        PERCPU_VMSAS.unregister(p, false).unwrap();
    }
}

// VMSA validity checks according to SVSM spec
fn check_vmsa(new: &VMSA, sev_features: u64, svme_mask: u64) -> bool {
    new.vmpl == RMPFlags::GUEST_VMPL.bits() as u8
        && new.efer & svme_mask == svme_mask
        && new.sev_features == sev_features
}

/// per-cpu request mapping area size (1GB)
pub(crate) fn core_create_vcpu(params: &RequestParams) -> Result<(), SvsmReqError> {
    let paddr = PhysAddr::from(params.rcx);
    let pcaa = PhysAddr::from(params.rdx);
    let apic_id: u32 = (params.r8 & 0xffff_ffff) as u32;

    // Check alignment
    if !paddr.is_page_aligned() || !pcaa.is_page_aligned() {
        return Err(SvsmReqError::invalid_address());
    }

    let vmsa_region =
        MemoryRegion::checked_new(paddr, PAGE_SIZE).ok_or(SvsmReqError::invalid_address())?;
    let caa_region =
        MemoryRegion::checked_new(pcaa, PAGE_SIZE).ok_or(SvsmReqError::invalid_address())?;

    // Check for region overlap
    if vmsa_region.overlap(&caa_region)
        || !valid_phys_region(&vmsa_region)
        || !valid_phys_region(&caa_region)
    {
        return Err(SvsmReqError::invalid_address());
    }

    let target_cpu = PERCPU_AREAS
        .get_by_apic_id(apic_id)
        .ok_or_else(SvsmReqError::invalid_parameter)?;

    // Prevent races between PVALIDATE and VMSA/CAA changes
    let lock = PVALIDATE_LOCK.lock_write();

    // Got valid gPAs and APIC ID, register VMSA immediately to avoid races
    PERCPU_VMSAS.register(paddr, pcaa, target_cpu.cpu_index(), true)?;

    // Time to map the VMSA. No need to clean up the registered VMSA on the
    // error path since this is a fatal error anyway.
    // SAFETY: the physical address is known to point to a VMSA which is not
    // already mapped.
    let new_vmsa = unsafe { PerCPUMapping::<VMSA>::create(paddr)? };
    let vaddr = new_vmsa.virt_addr();

    // Make sure the guest can't make modifications to the VMSA page
    rmp_revoke_guest_access(vaddr, PageSize::Regular).inspect_err(|_| {
        // SAFETY: this address has already been validated as a guest-owned
        // address.
        unsafe {
            core_create_vcpu_error_restore(Some(paddr), None);
        }
    })?;

    // TLB flush needed to propagate new permissions for the VMSA page
    flush_tlb_global_sync_page(vaddr, PageSize::Regular);

    let svme_mask: u64 = 1u64 << 12;

    // VMSA validity checks according to SVSM spec
    if !check_vmsa(&new_vmsa, params.sev_features, svme_mask) {
        // SAFETY: this address has already been validated as a guest-owned
        // address.
        unsafe {
            core_create_vcpu_error_restore(Some(paddr), Some(vaddr));
        }
        return Err(SvsmReqError::invalid_parameter());
    }

    // Set the VMSA bit
    // SAFETY: this page was already validated to be a guest-owned page.
    unsafe {
        rmp_set_guest_vmsa(vaddr).inspect_err(|_| {
            core_create_vcpu_error_restore(Some(paddr), Some(vaddr));
        })?;
    }

    assert!(PERCPU_VMSAS.set_used(paddr) == Some(target_cpu.cpu_index()));
    drop(lock);

    target_cpu.update_guest_vmsa_caa(paddr, pcaa);

    Ok(())
}

fn core_delete_vcpu(params: &RequestParams) -> Result<(), SvsmReqError> {
    let paddr = PhysAddr::from(params.rcx);

    if !(paddr.is_page_aligned() && PERCPU_VMSAS.vmsa_exists(paddr)) {
        return Err(SvsmReqError::invalid_parameter());
    }

    // Prevent races between PVALIDATE and VMSA/CAA changes
    let _lock = PVALIDATE_LOCK.lock_write();

    // Map the VMSA
    // SAFETY: the physical address is known to point to a VMSA which is not
    // already mapped.
    let mut del_vmsa = unsafe { PerCPUMapping::<VMSA>::create(paddr)? };

    // Clear EFER.SVME on deleted VMSA. If the VMSA is executing
    // disable() will loop until that is not the case
    del_vmsa.disable();
    let vaddr = del_vmsa.virt_addr();

    // Do not return early here, as we need to do a TLB flush
    // SAFETY: this page is known to already be in use as a guest VMSA.
    let res = unsafe { rmp_clear_guest_vmsa(vaddr).map_err(|_| SvsmReqError::invalid_address()) };

    // Unmap the page
    drop(del_vmsa);

    // Tell everyone the news and flush temporary mapping
    flush_tlb_global_sync_page(vaddr, PageSize::Regular);

    // All done, now de-register the VMSA
    if res.is_ok() {
        PERCPU_VMSAS.unregister(paddr, true)?;
    }

    res
}

/// Default bound on retrying an RMPADJUST that returns FAIL_INUSE, in TSC
/// ticks. About 3 ms at the 3.3 GHz TSC of the lab part.
pub(crate) const RETIRE_DEFAULT_INUSE_DEADLINE: u64 = 10_000_000;

/// How [`retire_guest_vcpu`] behaves.
#[derive(Debug, Clone, Copy)]
pub(crate) struct RetireOptions {
    /// How long to keep retrying an RMPADJUST that returns FAIL_INUSE, in
    /// TSC ticks. This does not bound the nested page fault loop described
    /// on [`retire_guest_vcpu`], which VMPL0 cannot interrupt.
    pub inuse_deadline: u64,
    /// Go on to the RMPADJUST when the host refuses AP_DESTROY. The vCPU is
    /// still retired, but KVM was not told, so the VM stops at the target's
    /// next VMRUN. That trades the whole VM for the guarantee. The watchdog
    /// uses it only as the last attempt on a slot whose plain retries the
    /// host kept refusing (`watchdog::RetryPolicy`).
    pub force: bool,
    /// Log one info line per retire. Each line goes out over the serial
    /// console and costs about 2.8 ms on the lab part, so a caller retiring
    /// several vCPUs in a row turns it off and logs after the last one.
    pub log: bool,
    /// The VMPL the target vCPU runs at. AP_DESTROY and the VMSA RMPADJUST
    /// name it, and the page revoke covers it and every VMPL below it.
    ///
    /// `None` (the default) takes the VMPL from the target's VMSA page, which
    /// the guest cannot write once the VMSA is registered. Every VMSA a guest
    /// can register through CREATE_VCPU is at `GUEST_VMPL` (`check_vmsa`), so
    /// the default retire is the guest VMPL retire, as before this option.
    /// `Some(v)` also requires the VMSA page to say `v`, so a caller that
    /// means a partition vCPU (VMPL1 in the Wallet shape) never retires a
    /// Linux vCPU by mistake. Either way the VMPL must be 1 to 3.
    ///
    /// A VMSA the monitor builds itself (uPolaris retire review, item b)
    /// needs one more option next to this one: the owner checks would then
    /// accept a VMSA registered with `guest_owned` false, and the hand-back
    /// would scrub the page and return it to the monitor without a grant.
    pub target_vmpl: Option<u64>,
}

impl Default for RetireOptions {
    fn default() -> Self {
        Self {
            inuse_deadline: RETIRE_DEFAULT_INUSE_DEADLINE,
            force: false,
            log: true,
            target_vmpl: None,
        }
    }
}

/// What a retire cost, filled in as far as it got. All times are TSC ticks.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct RetireStats {
    /// AP_DESTROY round trip to the host.
    pub ap_destroy_ticks: u64,
    /// Waiting for `PVALIDATE_LOCK`.
    pub lock_ticks: u64,
    /// From the first RMPADJUST on the VMSA to the one that succeeded. A
    /// target still in guest mode makes this the time until the host next
    /// takes it out.
    pub vmsa_ticks: u64,
    /// Entry to return.
    pub total_ticks: u64,
    /// RMPADJUST calls on the VMSA that returned FAIL_INUSE.
    pub inuse_retries: u64,
    /// Partition pages revoked at every VMPL the revoke covers.
    pub pages_revoked: usize,
    /// The host refused AP_DESTROY and `force` was set.
    pub ap_destroy_refused: bool,
    /// The old VMSA page was not handed back, with the status
    /// `RetireError::VmsaRelease` carries. Set even when a
    /// `RetireError::PageRevoke` is the error returned, which hides it.
    pub vmsa_release_failed: Option<u64>,
    /// The VMPL the retire targeted, 0 if it stopped before it knew. A
    /// retry of the page revoke covers the same VMPLs.
    pub vmpl: u8,
}

/// Why [`retire_guest_vcpu`] stopped. Every error before `PageRevoke` leaves
/// the RMP and the VMSA registry as they were. `NoMapping`, `Busy`,
/// `VmsaAdjust`, and `InvalidTarget` found on the re-check under the lock
/// come after AP_DESTROY, so the host has halted the target plane and the
/// guest must treat that CPU as gone and retry. `PageRevoke` and
/// `VmsaRelease` come after the vCPU is retired.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RetireError {
    /// Not a page-aligned, in-use, guest-created VMSA, or it does not run at
    /// `RetireOptions::target_vmpl` or at a VMPL from 1 to 3, or it is the
    /// calling vCPU's own guest VMPL VMSA, or it was deleted while this call
    /// waited for the lock.
    InvalidTarget,
    /// The partition page at this index is not a 4K-aligned guest page, or
    /// it is a registered VMSA or calling area.
    InvalidPage(usize),
    /// The VMSA page could not be mapped, either to read its VMPL before
    /// AP_DESTROY (then nothing has changed) or under the lock after it.
    NoMapping,
    /// The host refused AP_DESTROY. Carries SW_EXITINFO1, or u64::MAX if the
    /// GHCB response was malformed. Nothing was revoked.
    ApDestroy(u64),
    /// RMPADJUST on the VMSA kept returning FAIL_INUSE past the deadline.
    /// The host was already asked to destroy the plane, so a retry is safe.
    Busy(u64),
    /// RMPADJUST on the VMSA returned this status (or `RMPADJUST_FAULTED`).
    VmsaAdjust(u64),
    /// The vCPU is retired, but some partition pages may still be reachable
    /// from a VMPL the revoke covers. Every page and every VMPL was tried,
    /// and the pages that failed went to the caller's `on_held`
    /// ([`retire_guest_vcpu_held`]). The old VMSA page is still scrubbed and
    /// handed back. If that fails too, this error is the one reported, the
    /// VMSA page stays revoked as for `VmsaRelease`, and
    /// `RetireStats::vmsa_release_failed` says so.
    PageRevoke(RevokeFailure),
    /// The vCPU is retired and every partition page revoked, but the old
    /// VMSA page was not handed back to the guest. Carries the RMPADJUST
    /// status, or 0 if the host maps the page read-only so it could not be
    /// scrubbed. The page stays revoked from the guest, which leaks it but
    /// exposes nothing.
    VmsaRelease(u64),
}

/// The index of the first page in `pages` that is not a 4K guest page, or
/// that is a registered VMSA or calling area.
pub(crate) fn first_invalid_page(pages: &[PhysAddr]) -> Option<usize> {
    pages.iter().position(|pa| {
        let region = MemoryRegion::checked_new(*pa, PAGE_SIZE);
        !(pa.is_page_aligned()
            && region.is_some_and(|r| valid_phys_region(&r) && !PERCPU_VMSAS.overlaps(&r)))
    })
}

/// Revoke `pages` for VMPL `vmpl` and every VMPL below it, handing the ones
/// that failed to `on_held`. The caller holds `PVALIDATE_LOCK`, has checked
/// every page with [`first_invalid_page`] under it, and flushes the TLB
/// after dropping it. `key` is what an injected fault is keyed on.
fn revoke_partition_pages_locked(
    pages: &[PhysAddr],
    vmpl: u64,
    key: u64,
    on_held: &mut dyn FnMut(PhysAddr),
) -> (usize, Option<RevokeFailure>) {
    #[cfg(not(feature = "parttest"))]
    let _ = key;
    revoke_pages_with(pages, on_held, |pa| {
        let Ok(guard) = PerCPUPageMappingGuard::create_4k(pa) else {
            return revoke_page_with(vmpl, |_| RMPADJUST_FAULTED);
        };
        let vaddr = guard.virt_addr();
        fault_inject!(
            PageRevoke @ key,
            s => revoke_page_with(vmpl, |_| s),
            revoke_page_with(vmpl, |v| {
                fault_inject!(
                    PageRevokeVmpl @ key,
                    s => s,
                    // SAFETY: the caller checked the page is a guest page
                    // that is not a VMSA or calling area. Taking a VMPL's
                    // access away cannot expose SVSM memory.
                    unsafe {
                        rmp_adjust_status(
                            vaddr,
                            RMPFlags::from_bits_truncate(v) | RMPFlags::NONE,
                            PageSize::Regular,
                        )
                    }
                )
            })
        )
    })
}

/// The VMPL a retire targets: the VMSA page's own (`vmsa_vmpl`), which must
/// be 1 to 3 and match `RetireOptions::target_vmpl` when that is set.
fn retire_vmpl(opts: &RetireOptions, vmsa_vmpl: u64) -> Result<u64, RetireError> {
    resolve_target_vmpl(opts.target_vmpl, vmsa_vmpl).ok_or(RetireError::InvalidTarget)
}

/// The VMPL field of the VMSA page mapped at `vaddr`.
///
/// # Safety
/// `vaddr` must map a whole 4K page that VMPL0 can read.
unsafe fn vmsa_page_vmpl(vaddr: VirtAddr) -> u64 {
    // SAFETY: the vmpl field lies inside the page the caller maps.
    let raw = unsafe {
        vaddr
            .as_ptr::<u8>()
            .add(core::mem::offset_of!(VMSA, vmpl))
            .read_volatile()
    };
    u64::from(raw)
}

/// Revoke partition pages a retire left reachable, for `vmpl` (the retire's
/// `RetireStats::vmpl`) and every VMPL below it. The watchdog retries a
/// slot's held pages with it after [`RetireError::PageRevoke`]. Every page
/// and every VMPL is tried, and the pages that still fail go to `on_held`.
///
/// Errors: `InvalidTarget` for a `vmpl` outside 1 to 3, `InvalidPage` if a
/// page is no longer a 4K guest page or has become a VMSA or calling area
/// (then nothing is revoked, since the revoke would retire that VMSA), and
/// `PageRevoke` if some pages still failed. `key` is what an injected fault
/// is keyed on (the retired VMSA's GPA).
pub(crate) fn revoke_partition_pages(
    pages: &[PhysAddr],
    vmpl: u64,
    key: u64,
    on_held: &mut dyn FnMut(PhysAddr),
) -> Result<usize, RetireError> {
    if !(1..=3).contains(&vmpl) {
        return Err(RetireError::InvalidTarget);
    }
    let lock = PVALIDATE_LOCK.lock_write();
    if let Some(i) = first_invalid_page(pages) {
        return Err(RetireError::InvalidPage(i));
    }
    let (revoked, failure) = revoke_partition_pages_locked(pages, vmpl, key, on_held);
    drop(lock);
    flush_tlb_global_sync();
    match failure {
        None => Ok(revoked),
        Some(f) => Err(RetireError::PageRevoke(f)),
    }
}

/// Retire a guest vCPU at the VMPL its VMSA says (the guest VMPL for every
/// guest-created VMSA, see `RetireOptions::target_vmpl`), then revoke a
/// partition's pages.
///
/// This is the reclaim step of the CMVM watchdog (uPolaris threat model
/// section 9.3). Steps, in order:
///
/// 1. Check the target is a guest-created, in-use VMSA at a VMPL from 1 to 3
///    (and at `opts.target_vmpl` if set), that it is not the calling vCPU's
///    own guest VMPL VMSA, and that every page in `pages` is a 4K guest page
///    that is not a registered VMSA or calling area.
/// 2. GHCB AP_DESTROY for the target's APIC ID at the target VMPL, before
///    taking `PVALIDATE_LOCK`, so the host's kick has time to land. Without
///    it the retire still works but KVM is not told, and the VM stops at the
///    target's next VMRUN (measured on the lab part, 16 Nov 2026).
/// 3. Under `PVALIDATE_LOCK`, RMPADJUST the VMSA page to no access at the
///    target VMPL, which clears the VMSA attribute. Success is the hardware
///    proof that the vCPU is out of guest mode and can never re-enter. The
///    APM allows FAIL_INUSE here, which is retried until
///    `opts.inuse_deadline`. On the parts we have measured the hardware never
///    returns it: while the target is in guest mode the instruction raises a
///    nested page fault on the VMSA page, the host resumes it, and it runs
///    again. VMPL0 never regains control during that loop, so its length is
///    set by the host (about 7 us when the AP_DESTROY kick lands, about
///    0.8 ms when it misses and the target waits for its next timer exit).
///    A hostile host can stretch it, which is denial of service.
/// 4. Unregister the VMSA, revoke the target VMPL's and every lower VMPL's
///    access to each page in `pages`, then zero the old VMSA page and give it
///    back to the guest VMPL as `core_delete_vcpu` does. The guest VMPL is
///    where the page came from: every registered guest VMSA is a guest page.
///    Scrubbing anything the vCPU held is only safe after step 3, never after
///    the AP_DESTROY return.
///
/// The guest kernel must have taken the target CPU offline. An NMI sent to a
/// retired vCPU makes KVM refuse to run it and stops the VM, and the other
/// CPUs wedge waiting on it otherwise.
///
/// The page revoke tries every page and every VMPL even after one fails, so
/// one bad page never leaves the pages after it reachable. The pages some
/// VMPL may still reach then come back through
/// [`retire_guest_vcpu_held`], and a caller can retry them with
/// [`revoke_partition_pages`], as the watchdog does.
///
/// Partition pages are revoked at 4K. A page the guest validated as part of
/// a 2M RMP entry returns FAIL_SIZEMISMATCH at every VMPL. It counts in
/// `RevokeFailure::held` and `RevokeFailure::stuck`, and a retry cannot
/// revoke it until the host splits the RMP entry.
///
/// The stats come back with the error too, filled in as far as the call got.
/// The watchdog (`protocols::watchdog`) calls it when a watched vCPU misses
/// its deadline.
#[cfg_attr(
    not(feature = "parttest"),
    expect(
        dead_code,
        reason = "parttest is the only caller until the CMVM monitor lands"
    )
)]
pub(crate) fn retire_guest_vcpu(
    vmsa_pa: PhysAddr,
    pages: &[PhysAddr],
    opts: &RetireOptions,
) -> Result<RetireStats, (RetireError, RetireStats)> {
    retire_guest_vcpu_held(vmsa_pa, pages, opts, &mut |_| {})
}

/// [`retire_guest_vcpu`], handing each partition page that some VMPL may
/// still reach after the revoke to `on_held`, in order. That only happens
/// with [`RetireError::PageRevoke`].
pub(crate) fn retire_guest_vcpu_held(
    vmsa_pa: PhysAddr,
    pages: &[PhysAddr],
    opts: &RetireOptions,
    on_held: &mut dyn FnMut(PhysAddr),
) -> Result<RetireStats, (RetireError, RetireStats)> {
    let t_start = rdtsc();
    let mut stats = RetireStats::default();
    let res = retire_guest_vcpu_inner(vmsa_pa, pages, opts, &mut stats, on_held);
    stats.total_ticks = rdtsc() - t_start;
    match res {
        Ok(()) => Ok(stats),
        Err(e) => Err((e, stats)),
    }
}

fn retire_guest_vcpu_inner(
    vmsa_pa: PhysAddr,
    pages: &[PhysAddr],
    opts: &RetireOptions,
    stats: &mut RetireStats,
    on_held: &mut dyn FnMut(PhysAddr),
) -> Result<(), RetireError> {
    let t_start = rdtsc();

    if !vmsa_pa.is_page_aligned() {
        return Err(RetireError::InvalidTarget);
    }
    let cpu_index = match PERCPU_VMSAS.in_use_owner(vmsa_pa) {
        Some((index, true)) => index,
        _ => return Err(RetireError::InvalidTarget),
    };
    // AP_DESTROY names an APIC ID and a VMPL, not a VMSA, so the VMPL comes
    // from the VMSA page itself, before the host is told anything. Checked
    // again under the lock.
    let vmpl = {
        let g = PerCPUPageMappingGuard::create_4k(vmsa_pa).map_err(|_| RetireError::NoMapping)?;
        // SAFETY: the guard maps the whole VMSA page.
        retire_vmpl(opts, unsafe { vmsa_page_vmpl(g.virt_addr()) })?
    };
    // At most 3, checked above.
    stats.vmpl = vmpl as u8;
    // Destroying our own guest plane would leave this vCPU nothing to return
    // to, and KVM would stop the VM on the way back.
    if cpu_index == this_cpu().get_cpu_index() && vmpl == RMPFlags::GUEST_VMPL.bits() {
        return Err(RetireError::InvalidTarget);
    }
    // Checked here so a bad list is refused before the host is told
    // anything, and again under the lock below.
    if let Some(i) = first_invalid_page(pages) {
        return Err(RetireError::InvalidPage(i));
    }
    let apic_id = PERCPU_AREAS.get_by_cpu_index(cpu_index).apic_id();
    let npages = pages.len();
    // What a fault injected for this target is keyed on (parttest only).
    let key = u64::from(vmsa_pa);

    let destroy_vmpl = fault_inject!(
        ApDestroy @ key,
        _ => crate::protocols::faultinj::FAULT_BAD_VMPL,
        vmpl
    );
    let t_apd = rdtsc();
    let apd = with_current_ghcb(|ghcb| ghcb.ap_destroy(u64::from(apic_id), destroy_vmpl));
    stats.ap_destroy_ticks = rdtsc() - t_apd;
    if let Err(e) = apd {
        let code = match e {
            SvsmError::Ghcb(GhcbError::VmgexitError(info1, _)) => info1,
            _ => u64::MAX,
        };
        if !opts.force {
            return Err(RetireError::ApDestroy(code));
        }
        // Behind `log` like the audit line, so a watchdog forcing several
        // retires in one tick is not held up by the serial console. The
        // refusal is in the stats either way.
        if opts.log {
            log::warn!("retire: host refused AP_DESTROY for APIC {apic_id} ({code:#x}), forcing");
        }
        stats.ap_destroy_refused = true;
    }

    let t_lock = rdtsc();
    let lock = PVALIDATE_LOCK.lock_write();
    stats.lock_ticks = rdtsc() - t_lock;

    // Another CPU may have deleted or retired it while the lock was free, or
    // made one of the pages a VMSA, which the revoke below would retire.
    if PERCPU_VMSAS.in_use_owner(vmsa_pa) != Some((cpu_index, true)) {
        return Err(RetireError::InvalidTarget);
    }
    if let Some(i) = first_invalid_page(pages) {
        return Err(RetireError::InvalidPage(i));
    }

    let guard = fault_inject!(
        VmsaMap @ key,
        _ => Err(RetireError::NoMapping),
        PerCPUPageMappingGuard::create_4k(vmsa_pa).map_err(|_| RetireError::NoMapping)
    )?;
    let vaddr = guard.virt_addr();
    // A VMSA page cannot change while it is a VMSA, so a different VMPL here
    // means the page was retired and registered again while the lock was free.
    // SAFETY: the guard maps the whole VMSA page.
    if unsafe { vmsa_page_vmpl(vaddr) } != vmpl {
        return Err(RetireError::InvalidTarget);
    }

    // Fault injection: FAIL_INUSE results to fake before the real RMPADJUST.
    #[cfg(feature = "parttest")]
    let mut fake_inuse: u64 = fault_inject!(VmsaInuse @ key, n => n, 0);
    let t_vmsa = rdtsc();
    loop {
        let status = fault_inject!(
            if fake_inuse > 0 => {
                fake_inuse -= 1;
                RMPADJUST_FAIL_INUSE
            },
            fault_inject!(
                VmsaAdjust @ key,
                s => s,
                // SAFETY: the page is a registered guest-created VMSA. Taking
                // its VMPL's access and the VMSA attribute away cannot expose
                // SVSM memory.
                unsafe {
                    rmp_adjust_status(
                        vaddr,
                        RMPFlags::from_bits_truncate(vmpl) | RMPFlags::NONE,
                        PageSize::Regular,
                    )
                }
            )
        );
        match status {
            0 => break,
            RMPADJUST_FAIL_INUSE => {
                stats.inuse_retries += 1;
                if rdtsc() - t_vmsa > opts.inuse_deadline {
                    return Err(RetireError::Busy(stats.inuse_retries));
                }
                core::hint::spin_loop();
            }
            other => return Err(RetireError::VmsaAdjust(other)),
        }
    }
    stats.vmsa_ticks = rdtsc() - t_vmsa;

    // From here the vCPU is gone. Unregister before anything that can fail,
    // because the page is no longer a VMSA whatever happens next.
    if let Err(e) = PERCPU_VMSAS.unregister(vmsa_pa, true) {
        log::error!("retire: VMSA {vmsa_pa:#x} retired but not unregistered: {e:?}");
    }

    // Every page and every VMPL is tried, whatever fails, so one bad page
    // never leaves the pages after it reachable. The pages were checked
    // under this lock above.
    let (revoked, page_failure) = revoke_partition_pages_locked(pages, vmpl, key, on_held);
    stats.pages_revoked = revoked;
    let page_err = page_failure.map(RetireError::PageRevoke);

    // The old VMSA holds the last register state of whatever ran there.
    // Scrub it before any guest VMPL can read it again. A page the host
    // maps read-only would spin the write on nested page faults, so that one
    // is left revoked, as the PVALIDATE path does. The target VMPL lost its
    // access above. The other guest VMPLs never had access to a VMSA, so
    // revoking them first only makes sure (VMPL3 alone for a guest VMPL
    // target, VMPL2 and VMPL3 for a VMPL1 one).
    let others_none = (RMPFlags::GUEST_VMPL.bits()..=RMPFlags::VMPL3.bits())
        .filter(|&v| v != vmpl)
        .map(|v| {
            fault_inject!(
                ReleaseVmpl3 @ key,
                s => s,
                // SAFETY: the page is a guest page that is no longer a VMSA.
                unsafe {
                    rmp_adjust_status(
                        vaddr,
                        RMPFlags::from_bits_truncate(v) | RMPFlags::NONE,
                        PageSize::Regular,
                    )
                }
            )
        })
        .find(|&s| s != 0)
        .unwrap_or(0);
    let release = match others_none {
        0 if fault_inject!(ReleaseReadOnly @ key, _ => true, !writable_phys_addr(vmsa_pa)) => {
            Err(RetireError::VmsaRelease(0))
        }
        0 => {
            // SAFETY: a write to a page only VMPL0 can reach, through a
            // mapping this function owns.
            unsafe { zero_mem_region(vaddr, vaddr + PAGE_SIZE) };
            // The page goes back to the guest VMPL whatever the target VMPL
            // was, as `core_delete_vcpu` does: every registered guest VMSA
            // is a guest page. A monitor-built VMSA (retire review, item b)
            // would stop here and give the scrubbed page back to the
            // monitor, without a grant, since it is SVSM memory.
            match fault_inject!(
                ReleaseGrant @ key,
                s => s,
                // SAFETY: as above, the page is a scrubbed guest page.
                unsafe {
                    rmp_adjust_status(vaddr, RMPFlags::GUEST_VMPL | RMPFlags::RWX, PageSize::Regular)
                }
            ) {
                0 => Ok(()),
                s => Err(RetireError::VmsaRelease(s)),
            }
        }
        s => Err(RetireError::VmsaRelease(s)),
    };
    if let Err(RetireError::VmsaRelease(s)) = release {
        stats.vmsa_release_failed = Some(s);
    }

    drop(guard);
    drop(lock);
    // Make the new permissions visible everywhere.
    flush_tlb_global_sync();

    if opts.log {
        log_retire(
            vmsa_pa,
            cpu_index,
            apic_id,
            npages,
            stats,
            rdtsc() - t_start,
        );
        if let Some(RetireError::PageRevoke(f)) = page_err {
            log::warn!(
                "retire: VMSA {vmsa_pa:#x}: {} of {npages} pages still reachable ({} need a split or other fix), VMPL mask {:#x}, first index {} status {:#x}",
                f.held,
                f.stuck,
                f.vmpls,
                f.index,
                f.status
            );
        }
    }

    if let Some(e) = page_err {
        return Err(e);
    }
    release
}

/// The audit line for one retire. `to_flush` is entry to the final TLB
/// flush, without the log line itself.
fn log_retire(
    vmsa_pa: PhysAddr,
    cpu_index: usize,
    apic_id: u32,
    npages: usize,
    stats: &RetireStats,
    to_flush: u64,
) {
    log::info!(
        "retire: VMSA {vmsa_pa:#x} cpu {cpu_index} apic {apic_id} retired: ap_destroy {} lock {} vmsa {} to-flush {} ticks, inuse {}, pages {}/{}{}",
        stats.ap_destroy_ticks,
        stats.lock_ticks,
        stats.vmsa_ticks,
        to_flush,
        stats.inuse_retries,
        stats.pages_revoked,
        npages,
        if stats.ap_destroy_refused {
            ", AP_DESTROY refused"
        } else {
            ""
        }
    );
}

fn core_deposit_mem(_params: &RequestParams) -> Result<(), SvsmReqError> {
    log::info!("Request SVSM_REQ_CORE_DEPOSIT_MEM not yet supported");
    Err(SvsmReqError::unsupported_call())
}

fn core_withdraw_mem(_params: &RequestParams) -> Result<(), SvsmReqError> {
    log::info!("Request SVSM_REQ_CORE_WITHDRAW_MEM not yet supported");
    Err(SvsmReqError::unsupported_call())
}

fn protocol_supported(version: u32, version_min: u32, version_max: u32) -> u64 {
    if version >= version_min && version <= version_max {
        let ret_low: u64 = version_min.into();
        let ret_high: u64 = version_max.into();

        ret_low | (ret_high << 32)
    } else {
        0
    }
}

fn core_query_protocol(params: &mut RequestParams) -> Result<(), SvsmReqError> {
    let rcx: u64 = params.rcx;
    let protocol: u32 = (rcx >> 32).try_into().unwrap();
    let version: u32 = (rcx & 0xffff_ffffu64).try_into().unwrap();

    let ret_val = match protocol {
        SVSM_CORE_PROTOCOL => protocol_supported(
            version,
            CORE_PROTOCOL_VERSION_MIN,
            CORE_PROTOCOL_VERSION_MAX,
        ),
        SVSM_APIC_PROTOCOL => {
            // The APIC protocol is only supported if the calling CPU supports
            // alternate injection.
            if use_apic_emulation() {
                protocol_supported(
                    version,
                    APIC_PROTOCOL_VERSION_MIN,
                    APIC_PROTOCOL_VERSION_MAX,
                )
            } else {
                0
            }
        }
        SVSM_ATTEST_PROTOCOL => protocol_supported(
            version,
            ATTEST_PROTOCOL_VERSION_MIN,
            ATTEST_PROTOCOL_VERSION_MAX,
        ),
        #[cfg(feature = "vtpm")]
        SVSM_VTPM_PROTOCOL => protocol_supported(
            version,
            VTPM_PROTOCOL_VERSION_MIN,
            VTPM_PROTOCOL_VERSION_MAX,
        ),
        #[cfg(feature = "uefivars")]
        SVSM_UEFI_MM_PROTOCOL => protocol_supported(
            version,
            UEFI_MM_PROTOCOL_VERSION_MIN,
            UEFI_MM_PROTOCOL_VERSION_MAX,
        ),
        _ => 0,
    };

    params.rcx = ret_val;

    Ok(())
}

fn core_configure_vtom(params: &mut RequestParams) -> Result<(), SvsmReqError> {
    let query: bool = (params.rcx & 1) == 1;

    // Report that vTOM configuration is unsupported
    if query {
        params.rcx = 0;
        Ok(())
    } else {
        Err(SvsmReqError::invalid_request())
    }
}

/// Reserved bits per pvalidate-entry
const PVALIDATE_RSVD_MASK: u64 = 0xff0u64;

fn core_pvalidate_one(entry: u64) -> Result<(), SvsmReqError> {
    let mut flush = false;

    // Reject entry when reserved bits are set
    if (entry & PVALIDATE_RSVD_MASK) != 0 {
        return Err(SvsmReqError::invalid_parameter());
    }

    let (page_size_bytes, valign, huge) = match entry & 3 {
        0 => (PAGE_SIZE, VIRT_ALIGN_4K, PageSize::Regular),
        1 => (PAGE_SIZE_2M, VIRT_ALIGN_2M, PageSize::Huge),
        _ => return Err(SvsmReqError::invalid_parameter()),
    };

    let valid = match (entry & 4) == 4 {
        true => PvalidateOp::Valid,
        false => PvalidateOp::Invalid,
    };
    let ign_cf = (entry & 8) == 8;

    let paddr = PhysAddr::from(entry).page_align();

    if !paddr.is_aligned(page_size_bytes) {
        return Err(SvsmReqError::invalid_parameter());
    }

    let r =
        MemoryRegion::checked_new(paddr, page_size_bytes).ok_or(SvsmReqError::invalid_address())?;

    if !valid_phys_region(&r) {
        log::debug!("Invalid phys address: {paddr:#x}");
        return Err(SvsmReqError::invalid_address());
    }

    let guard = PerCPUPageMappingGuard::create(paddr, paddr + page_size_bytes, valign)?;
    let vaddr = guard.virt_addr();

    if valid == PvalidateOp::Invalid {
        flush = true;
        rmp_revoke_guest_access(vaddr, huge)?;
    }

    // SAFETY: the physical address was guaranteed to be a guest address and
    // cannot affect memory safety.
    unsafe {
        pvalidate(vaddr, huge, valid).or_else(|err| match err {
            SvsmError::SevSnp(SevSnpError::FAIL_UNCHANGED(_)) if ign_cf => Ok(()),
            _ => Err(err),
        })?;
    }

    if valid == PvalidateOp::Valid {
        // Zero out a page when it is validated and before giving other VMPLs
        // access to it. This is necessary to prevent a possible HV attack:
        //
        // Attack scenario:
        //   1) SVSM stores secrets in VMPL0 memory at GPA A
        //   2) HV invalidates GPA A and maps the SPA to GPA B, which is in the
        //      OS range of GPAs
        //   3) Guest OS asks SVSM to validate GPA B
        //   4) SVSM validates page and gives OS access
        //   5) OS can now read SVSM secrets from GPA B
        //
        // The SVSM will not notice the attack until it tries to access GPA A
        // again. Prevent it by clearing every page before giving access to
        // other VMPLs.
        //
        // Be careful to not clear GPAs which the HV might have mapped
        // read-only, as the write operation might cause infinite #NPF loops.
        //
        // Special thanks to Tom Lendacky for reporting the issue and tracking
        // down the #NPF loops.
        //
        if writable_phys_addr(paddr) {
            // SAFETY: paddr is validated at the beginning of the function, and
            // we trust PerCPUPageMappingGuard::create() to return a valid
            // vaddr pointing to a mapped region of at least page_size_bytes
            // size.
            unsafe {
                zero_mem_region(vaddr, vaddr + page_size_bytes);
            }
        } else {
            log::warn!("Refusing PVALIDATE grant on non-writable PA {paddr:#x}");
            return Err(SvsmReqError::invalid_address());
        }
        // SAFETY: the address was validated earlier as a guest page and thus
        // memory safety is not affected.
        unsafe {
            rmp_grant_guest_access(vaddr, huge)?;
        }
    }

    if flush {
        flush_tlb_global_sync_page(vaddr, huge);
    }

    Ok(())
}

fn core_pvalidate(params: &RequestParams) -> Result<(), SvsmReqError> {
    let gpa = PhysAddr::from(params.rcx);

    if !gpa.is_aligned(8) {
        return Err(SvsmReqError::invalid_parameter());
    }

    let paddr = gpa.page_align();
    let offset = gpa.page_offset();

    // Take lock to prevent races with CREATE_VCPU calls
    let _lock = PVALIDATE_LOCK.lock_read();

    let guard = PerCPUPageMappingGuard::create_4k(paddr)?;

    let request_ptr = guard.guest_ptr::<PValidateRequest>(offset)?;
    let mut request = request_ptr.read()?;

    let entries = request.entries;
    let next = request.next;

    let max_entries: u16 = ((PAGE_SIZE - offset - size_of::<PValidateRequest>())
        / size_of::<u64>())
    .try_into()
    .unwrap();

    if entries == 0 || entries > max_entries || entries <= next {
        return Err(SvsmReqError::invalid_parameter());
    }

    let entries_offset = offset + size_of::<PValidateRequest>();
    let entries_ptr = guard.guest_slice::<u64>(entries_offset, entries as usize)?;

    let mut loop_result = Ok(());

    for i in next..entries {
        let entry = match entries_ptr.read(i as usize) {
            Ok(v) => v,
            Err(e) => {
                loop_result = Err(e.into());
                break;
            }
        };

        loop_result = core_pvalidate_one(entry);
        match loop_result {
            Ok(()) => request.next += 1,
            Err(SvsmReqError::RequestError(..)) => break,
            Err(SvsmReqError::FatalError(..)) => return loop_result,
        }
    }

    if let Err(e) = request_ptr.write(request) {
        loop_result = Err(e.into());
    }

    loop_result
}

fn core_remap_ca(params: &RequestParams) -> Result<(), SvsmReqError> {
    let gpa = PhysAddr::from(params.rcx);

    if !gpa.is_page_aligned() {
        return Err(SvsmReqError::invalid_parameter());
    }

    // Prevent races between PVALIDATE and VMSA/CAA changes
    let _lock = PVALIDATE_LOCK.lock_write();

    // Temporarily map new CAA to clear it
    PerCPUPageMappingGuard::create_4k(gpa)?
        .guest_ptr::<SvsmCaa>(0)?
        .write(SvsmCaa::zeroed())?;

    // Clear any pending interrupt state before remapping the calling area to
    // ensure that any pending lazy EOI has been processed.
    clear_pending_interrupts();

    let mut vmsa_ref = this_cpu().guest_vmsa_ref();
    let caa = vmsa_ref.caa_phys();

    // Check if address is not used as VMSA or CAA already and update
    // PERCPU_VMSAS.
    if let Some(cur_caa) = caa {
        if cur_caa == gpa {
            // Remapping to current CAA is a no-op
            return Ok(());
        }
        PERCPU_VMSAS.remap_ca(cur_caa, gpa)?;
    }

    vmsa_ref.update_caa(Some(gpa));

    Ok(())
}

pub fn core_protocol_request(request: u32, params: &mut RequestParams) -> Result<(), SvsmReqError> {
    match request {
        SVSM_REQ_CORE_REMAP_CA => core_remap_ca(params),
        SVSM_REQ_CORE_PVALIDATE => core_pvalidate(params),
        SVSM_REQ_CORE_CREATE_VCPU => core_create_vcpu(params),
        SVSM_REQ_CORE_DELETE_VCPU => core_delete_vcpu(params),
        SVSM_REQ_CORE_DEPOSIT_MEM => core_deposit_mem(params),
        SVSM_REQ_CORE_WITHDRAW_MEM => core_withdraw_mem(params),
        SVSM_REQ_CORE_QUERY_PROTOCOL => core_query_protocol(params),
        SVSM_REQ_CORE_CONFIGURE_VTOM => core_configure_vtom(params),
        _ => Err(SvsmReqError::unsupported_call()),
    }
}
