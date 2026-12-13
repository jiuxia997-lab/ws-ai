# Issue #30 R13 pre-registration

Freeze = commit adding this document. CH-0.7 Assembly-CSharp SHA256
AD39BF8EA8C4C05FAE8708B22F35247B1C741E77076945F9FA0DB7A1276F6BD7.
Release WsTrainPlugin SHA256 2EE2875770DA2F4C29C3321CAD2328990D2BCB1DA34BCD0BAC261EFCB9ED609D.
Read-only fixture checkpoint SHA256 5a21f5b91dd51a87a9e983ef2be179e5666b54b4350cb7bb859878867d1cdb74.

All runs use one fresh isolated client process each via Run-NativeArenaProbe.ps1
-Games 1 -ActEnumerate, no training. Development captures 0,1,2 are excluded.
Separate online checks, outside the natural denominator:

* 3 bd2/xingta Seat 1 ActiveEpisode RejectFirstMain. Require no model execution of the rejected
  frame and V6 main entry/return plus independent state change. Quarantine the deliberate refusal.
* 4 airen/bd2 Seat 2 ActiveEpisode. Check actual reset, six-type menu stream, ordered
  requests, receipts, winner reward, terminal vs truncation, independent frozen-policy audit.
* 5 bd2/xingta Seat 1 ActExecuteExperiment ActProbe FixtureBrdAct 1 FixtureBrdAnswer accept
  FixtureActFault. Check actual post-payment failure, no second attempt or success, quarantine.

Independent natural holdout: Seat 0 RecordReplay, four games 6 tuizi/airen,
7 airen/bd2, 8 bd2/xingta, 9 xingta/tuizi. Count failures, exceptions and truncations.
No replacements. Validate fingerprints, distinct logs, run_evidence, winner, zero inference,
strict first difference and checked successors via CardParityTape. Report plain Tape separately.
Retain 20 natural frames per type and 10 distinct real logs. No threshold substitution.
Any fixes following holdout require new freeze and new samples.
