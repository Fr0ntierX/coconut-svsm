// SPDX-License-Identifier: MIT OR Apache-2.0
//
// Copyright (c) 2026 Fr0ntierX
//
// The parts of the VMPL0 retire (F0X-75) that are plain logic, so they can
// be tested on the host.

/// The lowest-privilege VMPL.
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
