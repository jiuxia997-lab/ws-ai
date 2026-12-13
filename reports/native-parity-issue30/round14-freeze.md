# Issue #30 R14 pre-registration

Freeze is the commit adding this file. Use the existing Run-NativeArenaProbe.ps1
in an isolated CH-0.7 copy with -ActEnumerate, one process at a time. No optimizer,
training, replay injection or replacement of failures. R13 originals and the R14
development two-game bridge smoke test are excluded from this new holdout.

| Artifact | SHA256 |
|---|---|
| Assembly-CSharp.dll | AD39BF8EA8C4C05FAE8708B22F35247B1C741E77076945F9FA0DB7A1276F6BD7 |
| Release WsTrainPlugin.dll | 3811E51166FD814A20D8FD9DA53203C504DAC4EED45ADC0E4E820795FC84663C |
| isolated fixture | 0e7ed00c84b40b9dba0a0c425f4a8f554f2ca40eac120242d00ce1404c547463 |
| bd2 | 7933DE3EB4BE647688B3ACE8D352A002E1E63848B42562F6A22EC18006F9D18C |
| airen | 28B85DB0BB6B77BC588F7EEDCEA994EEF539368CD994594B93E0D4EEC313D5E7 |
| xingta | 1DC32C13CB0E4D20DEC96D8D7A1D3C0E09E57CA244EE5B09980D3DDB1CFDD0A5 |
| tuizi | D5553E7A733A7D43B0CB29169403AF8FAE5DDA188E1B58030F28975BEE92AFE2 |

Local deck file hashes include checkout line endings. R13 weights unavailable.
The isolated fixture uses torch.manual_seed(14030), ArenaNet([]), encoding 2,
v3 and deck_signature r14-isolated-untrained. Protocol testing only.

- N0..N3 in order, Seat 0, Games 1, RecordReplay. P1/P2 pairs bd2/airen,
  airen/xingta, xingta/tuizi, tuizi/bd2. Preserve all results, run_evidence
  natural then both CardParityTape and Tape. No RNG seed claim for V6.
- A0 then A1, ActiveEpisode, Games 2 each, separate from natural frames.
  A0 seat 2 airen/bd2. A1 seat 1 tuizi/xingta with RejectFirstMain once.
  Verify checkpoint recomputation, ledger, winner and zero training eligibility.
  Timeout 135 seconds per process. Keep every failure.

## R14b independent addendum

The original frozen results remain fixed at dab7c1c9b657f7e03bee46d1d9232037def0e411.
N1 stopped at boundary 20 after discard then StageSend. N3 has a V6 counter
exception. Following these observations and the backup legality review, freeze
the Python-only correction at the commit adding this section. Keep the same
plugin, assembly, deck and weight hashes. Recheck N0..N3 separately as known
inputs. Reserve two more isolated V6 games, N4 airen/xingta (compound payment)
then N5 tuizi/bd2 (counter risk), same natural settings, no replacements.
A0/A1 used unchanged native and active code. No further policy runs planned.
