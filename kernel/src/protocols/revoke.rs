// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Copyright (c) 2026 Fr0ntierX
//
// The parts of the VMPL0 retire (F0X-75) that are plain logic, so they can
// be tested on the host: which VMPL a retire targets, and the partition page
// revoke over a callback that runs one RMPADJUST.
//
// The revoke tries every page and every VMPL even after one fails. Stopping
// at the first failure left every page after it reachable: on 19 Nov 2026 a
// revoke failing at index 0 left both pages of the list held, and one page
// validated as part of a 2M RMP entry at the front of a partition's list
// would leave the whole partition reachable after its vCPU is gone.

use crate::address::PhysAddr;

/// The lowest-privilege VMPL. A revoke covers its start VMPL through this.
const LAST_VMPL: u64 = 3;

/// The VMPL a retire targets, from the VMPL in the target's VMSA page and
/// `RetireOptions::target_vmpl` (`want`): the VMSA's VMPL, if it is 1 to 3
/// and matches `want` when that is set. `None` refuses the retire.
pub(crate) fn resolve_target_vmpl(want: Option<u64>, vmsa_vmpl: u64) -> Option<u64> {
    match (want, vmsa_vmpl) {
        (Some(w), v) if w != v => None,
        (_, v @ 1..=LAST_VMPL) => Some(v),
        _ => None,
    }
}

/// What a partition page revoke left behind (`RetireError::PageRevoke`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct RevokeFailure {
    /// Index of the first page that failed, in the list the call was given.
    pub index: usize,
    /// The first non-zero RMPADJUST status on that page, or
    /// `RMPADJUST_FAULTED` if the page could not be mapped.
    pub status: u64,
    /// Pages that at least one VMPL may still reach.
    pub held: usize,
    /// Of those, pages whose every failure is one a retry cannot change
    /// ([`revoke_status_retryable`]), such as a page validated as part of a
    /// 2M RMP entry.
    pub stuck: usize,
    /// Bit n set: a revoke for VMPL n failed on at least one page, so VMPL n
    /// may still reach it.
    pub vmpls: u8,
}

impl RevokeFailure {
    /// A retry of the held pages could revoke at least one more of them.
    pub fn retryable(&self) -> bool {
        self.held > self.stuck
    }
}

/// Whether retrying a partition page revoke that returned `status` can
/// succeed. FAIL_INPUT (1), FAIL_PERMISSION (2) and FAIL_SIZEMISMATCH (6)
/// come from the request or the page's RMP entry, which a retry does not
/// change. A page the guest validated as part of a 2M RMP entry fails every
/// 4K RMPADJUST with FAIL_SIZEMISMATCH until that entry is split, which only
/// the host can do (PSMASH). A mapping failure (`RMPADJUST_FAULTED`) and
/// FAIL_INUSE can clear, and an unknown status is given the benefit of the
/// doubt, since retries are bounded anyway.
pub(crate) fn revoke_status_retryable(status: u64) -> bool {
    !matches!(status, 1 | 2 | 6)
}

/// What revoking one partition page did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PageRevokeResult {
    /// Bit n set: the RMPADJUST that takes VMPL n's access failed.
    pub failed: u8,
    /// The first non-zero status.
    pub status: u64,
    /// Every failure was one a retry cannot change.
    pub stuck: bool,
}

/// Revoke one page for VMPL `from` and every VMPL below it, with `adjust`
/// running the RMPADJUST to no access for one VMPL and returning its status.
/// A failure at one VMPL does not stop the VMPLs below it from being
/// revoked.
pub(crate) fn revoke_page_with(from: u64, mut adjust: impl FnMut(u64) -> u64) -> PageRevokeResult {
    let mut res = PageRevokeResult::default();
    let mut all_stuck = true;
    for vmpl in from..=LAST_VMPL {
        let status = adjust(vmpl);
        if status == 0 {
            continue;
        }
        if res.failed == 0 {
            res.status = status;
        }
        res.failed |= 1 << vmpl;
        all_stuck &= !revoke_status_retryable(status);
    }
    res.stuck = res.failed != 0 && all_stuck;
    res
}

/// Revoke every page in `pages` with `revoke`, going on past failures, and
/// hand each page some VMPL may still reach to `on_held`, in order. Returns
/// how many pages were revoked, and what the rest left behind if any failed.
pub(crate) fn revoke_pages_with(
    pages: &[PhysAddr],
    mut on_held: impl FnMut(PhysAddr),
    mut revoke: impl FnMut(PhysAddr) -> PageRevokeResult,
) -> (usize, Option<RevokeFailure>) {
    let mut revoked = 0;
    let mut failure: Option<RevokeFailure> = None;
    for (index, pa) in pages.iter().enumerate() {
        let res = revoke(*pa);
        if res.failed == 0 {
            revoked += 1;
            continue;
        }
        on_held(*pa);
        let f = failure.get_or_insert(RevokeFailure {
            index,
            status: res.status,
            held: 0,
            stuck: 0,
            vmpls: 0,
        });
        f.held += 1;
        f.stuck += usize::from(res.stuck);
        f.vmpls |= res.failed;
    }
    (revoked, failure)
}

#[cfg(test)]
mod tests {
    extern crate alloc;

    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    const FAULTED: u64 = u64::MAX;
    const SIZEMISMATCH: u64 = 6;

    fn pa(i: usize) -> PhysAddr {
        PhysAddr::from(0x10_0000 + i * 0x1000)
    }

    fn list(n: usize) -> Vec<PhysAddr> {
        (0..n).map(pa).collect()
    }

    /// Pages left held, pages revoked, the failure, and every (page, VMPL)
    /// RMPADJUST in the order it ran.
    type Run = (
        Vec<PhysAddr>,
        usize,
        Option<RevokeFailure>,
        Vec<(usize, u64)>,
    );

    /// Runs the revoke over `n` pages from VMPL `from`, where `status(page,
    /// vmpl)` is what each RMPADJUST returns.
    fn run(n: usize, from: u64, status: impl Fn(usize, u64) -> u64) -> Run {
        let mut held = Vec::new();
        let mut calls = Vec::new();
        let (revoked, failure) = revoke_pages_with(
            &list(n),
            |p| held.push(p),
            |p| {
                let page = (usize::from(p) - 0x10_0000) / 0x1000;
                revoke_page_with(from, |vmpl| {
                    calls.push((page, vmpl));
                    status(page, vmpl)
                })
            },
        );
        (held, revoked, failure, calls)
    }

    #[test]
    fn every_page_and_vmpl_is_tried() {
        let (pages, revoked, failure, calls) = run(3, 2, |_, _| 0);
        assert!(pages.is_empty());
        assert_eq!(revoked, 3);
        assert_eq!(failure, None);
        assert_eq!(calls, vec![(0, 2), (0, 3), (1, 2), (1, 3), (2, 2), (2, 3)]);
    }

    // The 19 Nov case: a failure at index 0 must not leave the later pages
    // reachable.
    #[test]
    fn a_failure_at_index_0_does_not_stop_the_rest() {
        let (pages, revoked, failure, calls) =
            run(4, 2, |page, _| if page == 0 { FAULTED } else { 0 });
        assert_eq!(revoked, 3);
        assert_eq!(pages, vec![pa(0)]);
        assert_eq!(
            failure,
            Some(RevokeFailure {
                index: 0,
                status: FAULTED,
                held: 1,
                stuck: 0,
                vmpls: 0b1100,
            })
        );
        // Every page, every VMPL, the failed page included.
        assert_eq!(calls.len(), 8);
    }

    #[test]
    fn a_failed_vmpl_does_not_stop_the_vmpls_below_it() {
        let page_1_at_vmpl1 = |page, vmpl| match (page, vmpl) {
            (1, 1) => FAULTED,
            _ => 0,
        };
        let (pages, _, failure, calls) = run(2, 1, page_1_at_vmpl1);
        assert_eq!(calls, vec![(0, 1), (0, 2), (0, 3), (1, 1), (1, 2), (1, 3)]);
        assert_eq!(pages, vec![pa(1)]);
        let f = failure.unwrap();
        assert_eq!((f.index, f.held, f.vmpls), (1, 1, 0b0010));
    }

    #[test]
    fn failures_are_collected_across_pages() {
        // Page 1 is 2M-validated (fails everywhere), page 3 fails at VMPL3
        // only, with a status a retry can clear.
        let (pages, revoked, failure, _) = run(5, 2, |page, vmpl| match (page, vmpl) {
            (1, _) => SIZEMISMATCH,
            (3, 3) => FAULTED,
            _ => 0,
        });
        assert_eq!(revoked, 3);
        assert_eq!(pages, vec![pa(1), pa(3)]);
        let f = failure.unwrap();
        assert_eq!(
            f,
            RevokeFailure {
                index: 1,
                status: SIZEMISMATCH,
                held: 2,
                stuck: 1,
                vmpls: 0b1100,
            }
        );
        assert!(f.retryable());
    }

    #[test]
    fn a_2m_page_is_held_and_stuck() {
        let (pages, revoked, failure, _) =
            run(2, 2, |page, _| if page == 0 { SIZEMISMATCH } else { 0 });
        assert_eq!(revoked, 1);
        assert_eq!(pages, vec![pa(0)]);
        let f = failure.unwrap();
        assert_eq!((f.held, f.stuck, f.vmpls), (1, 1, 0b1100));
        assert!(!f.retryable());
    }

    #[test]
    fn a_retry_revokes_only_the_held_pages() {
        let mut tried = Vec::new();
        let mut attempt = |pages: &[PhysAddr], fail: bool| {
            let mut held = Vec::new();
            let (n, f) = revoke_pages_with(
                pages,
                |p| held.push(p),
                |p| {
                    tried.push(p);
                    revoke_page_with(2, |_| if fail && p == pa(0) { FAULTED } else { 0 })
                },
            );
            (n, f, held)
        };
        let (n, f, held) = attempt(&list(3), true);
        assert_eq!((n, held.clone()), (2, vec![pa(0)]));
        assert!(f.unwrap().retryable());
        let (n, f, still) = attempt(&held, false);
        assert_eq!((n, f), (1, None));
        assert!(still.is_empty());
        assert_eq!(tried, vec![pa(0), pa(1), pa(2), pa(0)]);
    }

    #[test]
    fn the_target_vmpl_comes_from_the_vmsa_and_must_match() {
        // Default: whatever the VMSA says, VMPL2 for every guest-created one.
        assert_eq!(resolve_target_vmpl(None, 2), Some(2));
        assert_eq!(resolve_target_vmpl(None, 1), Some(1));
        assert_eq!(resolve_target_vmpl(None, 3), Some(3));
        // A caller that names a VMPL never retires a VMSA at another one.
        assert_eq!(resolve_target_vmpl(Some(1), 1), Some(1));
        assert_eq!(resolve_target_vmpl(Some(1), 2), None);
        assert_eq!(resolve_target_vmpl(Some(2), 1), None);
        // Never VMPL0, never past VMPL3.
        assert_eq!(resolve_target_vmpl(None, 0), None);
        assert_eq!(resolve_target_vmpl(Some(0), 0), None);
        assert_eq!(resolve_target_vmpl(None, 4), None);
        assert_eq!(resolve_target_vmpl(Some(4), 4), None);
    }

    #[test]
    fn statuses_a_retry_cannot_change() {
        for s in [1, 2, 6] {
            assert!(!revoke_status_retryable(s));
        }
        for s in [3, FAULTED, 0x40] {
            assert!(revoke_status_retryable(s));
        }
        // Mixed: one VMPL stuck, one retryable, so the page is not stuck.
        let r = revoke_page_with(2, |v| if v == 2 { SIZEMISMATCH } else { FAULTED });
        assert_eq!((r.failed, r.status, r.stuck), (0b1100, SIZEMISMATCH, false));
    }
}
