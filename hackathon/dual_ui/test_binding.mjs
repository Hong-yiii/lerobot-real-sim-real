import assert from "node:assert/strict";
import test from "node:test";
import { bindOptions } from "./static/binding.js";

const option = (choice_id, detection_id, box) => ({ choice_id, detection_id, box, label: choice_id });
const det = (id, box) => ({ id, box, label: "wooden block" });

test("an option follows its track as the object moves", () => {
  const options = [option("choice_1", 7, [100, 100, 160, 160])];
  const first = bindOptions(options, [det(7, [100, 100, 160, 160])], {}, 0);
  const moved = bindOptions(options, [det(7, [300, 120, 360, 180])], first.memory, 1);

  assert.deepEqual(moved.drawn[0].box, [300, 120, 360, 180]);
  assert.equal(moved.drawn[0].state, "live");
});

test("a lost track keeps its last box and when it was last seen", () => {
  const options = [option("choice_1", 7, [100, 100, 160, 160])];
  const seen = bindOptions(options, [det(7, [120, 100, 180, 160])], {}, 5);
  const lost = bindOptions(options, [], seen.memory, 8);

  assert.equal(lost.drawn[0].state, "lost");
  assert.deepEqual(lost.drawn[0].box, [120, 100, 180, 160]);
  assert.equal(lost.drawn[0].lastSeen, 5);
});

test("a model-drawn option adopts the live track it overlaps, then follows it", () => {
  const options = [option("choice_2", -1, [400, 400, 460, 460])];
  const bound = bindOptions(options, [det(9, [405, 402, 462, 461])], {}, 0);
  const moved = bindOptions(options, [det(9, [600, 400, 660, 460])], bound.memory, 1);

  assert.equal(bound.drawn[0].trackId, 9);
  assert.deepEqual(moved.drawn[0].box, [600, 400, 660, 460]);
});

test("a model-drawn option with nothing under it stays untracked", () => {
  const drawn = bindOptions([option("choice_3", -1, [10, 10, 40, 40])], [det(9, [500, 500, 560, 560])], {}, 0).drawn;

  assert.equal(drawn[0].state, "untracked");
});

test("a track already named by one option is not adopted by another", () => {
  const options = [option("choice_1", 9, [400, 400, 460, 460]), option("choice_2", -1, [400, 400, 460, 460])];
  const { drawn } = bindOptions(options, [det(9, [400, 400, 460, 460])], {}, 0);

  assert.equal(drawn[0].trackId, 9);
  assert.equal(drawn[1].trackId, null);
});

test("binding never changes the options or memory it was given", () => {
  const options = Object.freeze([Object.freeze(option("choice_1", 7, [1, 1, 2, 2]))]);
  const memory = Object.freeze({});

  assert.doesNotThrow(() => bindOptions(options, [det(7, [3, 3, 4, 4])], memory, 0));
});

test("a lost option re-adopts a new track that reappears where it was last seen", () => {
  const options = [option("choice_4", 38, [550, 380, 830, 530])];
  const seen = bindOptions(options, [det(38, [550, 380, 830, 530])], {}, 0);
  const lost = bindOptions(options, [], seen.memory, 2);
  const back = bindOptions(options, [det(73, [556, 384, 834, 528])], lost.memory, 3);

  assert.equal(back.drawn[0].trackId, 73);
  assert.equal(back.drawn[0].state, "live");
});
