# Project goals

Get two LeRobot arms to perform a repeatable handoff under Rua control. The
working demo is a peg transfer between two SO-101 followers. Confirm the
hardware and object with the delivered environment. Once the transfer is
reliable, extend it to one arm holding the socket while the other inserts the
peg.

## Milestones

1. **Experiment now in MuJoCo.** Start every candidate from the shared Rua
   baseline. The model-free smoke run verifies coordinated motion and three
   camera feeds. Use the fixture to try changes to approach, timing, or recovery
   while the LeRobot scene is pending. Run candidates with the
   [experiment harness](hackathon/README.md).
2. **Bring up both arms in the LeRobot scene.** Connect one Rua plant socket per
   arm in the same world, verify the joint mapping and shared coordinate frame,
   and get a scripted transfer working from repeatable resets. Check that the
   evaluator distinguishes a successful transfer, a dropped peg, and an
   arm–arm collision using scene feedback.
3. **Demonstrate reliable transfer.** Count a handoff when the donor releases,
   the receiver keeps the peg through the settling window, and the trial has
   neither a drop nor an arm–arm collision. The proposed first gate is at least
   **16 clean handoffs in 20 held-out resets with zero arm–arm collisions
   across all 20 trials**. Confirm the gate and settling window when the scene
   is available.

## How we build and compare changes

- **Start with the smallest working behavior.** Reuse Rua's leases and action
  sequences. Get the scripted transfer repeatable before adding a learned
  policy or insertion.
- **Prove the evaluator before tuning.** Check it against known outcomes,
  then fix the metric, reset cases, and pass criteria. Record the reference
  commit and its score before changing behavior. Give candidates the same
  tuning resets and save a separate set for comparing the winner with the
  reference.
- **Isolate parallel experiments.** Give each hypothesis a worktree and each
  live run its own simulator and endpoints. Keep both arms in that run's
  shared world. Keep evaluation changes separate from behavior changes so
  every candidate is scored on the same terms.
- **Keep changes that earn their place.** Change one behavior per attempt.
  Record the hypothesis, commit, reset set, clean handoffs over trials,
  collisions, regression checks, and keep or revert decision. Include
  timeouts and failed trials in the results. Check improvements against
  actual motion and scene feedback, and keep raw run artifacts under the
  ignored `runs/` directory.

Adapted from [pstack's engineering principles](https://github.com/cursor/plugins/blob/main/pstack/README.md)
and [hillclimb playbook](https://github.com/cursor/plugins/blob/main/pstack/skills/poteto-mode/playbooks/hillclimb.md).
