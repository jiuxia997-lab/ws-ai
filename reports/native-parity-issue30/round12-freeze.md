# Issue 30 R12 holdout registration

Freeze at the commit introducing this file. CyberWS reference a65d117, CH-0.7 isolated client,
Release plugin SHA256 00F8D6FE84C2030D8EC39F471C5DA769218D9D04D4DC0DF1C3BCCE06729B98E1.
Development only: 0/1 directed, 2/3 V6. Never include these in holdout.

Run-NativeArenaProbe.ps1 -Seat 0 -Games 1 -RecordReplay -ActEnumerate.
V6 both seats. Exactly four new games, no replacement, numbered from 6:
6 bd2/xingta, 7 xingta/tuizi, 8 tuizi/airen, 9 airen/bd2.
Report all failures and truncations. Require distinct logs with valid run evidence,
winner, zero inference, no first difference and all compared frames with checked successors.
Report legacy Tape separately. Keep original 10-log and 20-natural-frame gates.
No training. Any subsequent fix requires a new freeze and fresh holdout.
