import assert from "node:assert/strict";
import test from "node:test";
import { validateCsv } from "../validate_generic_datasets.mjs";

const header = "t_s,lat_deg,lon_deg,height_m,vn_mps,ve_mps,vd_mps,pos_std_n_m,pos_std_e_m,pos_std_d_m,vel_std_n_mps,vel_std_e_mps,vel_std_d_mps,heading_rad";
const extended = `${header},vel_cov_ne_m2ps2,vel_cov_nd_m2ps2,vel_cov_ed_m2ps2`;
const horizontal = [0, 43, -79, 120, 2, 3, "NaN", 3, 3, 5, 0.5, 0.6, "NaN", "NaN", 0.1, 0, 0];

function text(columns, row) {
  return `${columns}\n${row.join(",")}\n`;
}

test("generic validator retains legacy and correlated horizontal formats", async () => {
  const legacy = [0, 43, -79, 120, 2, 3, 0, 3, 3, 5, 0.5, 0.6, 0.8, "NaN"];
  assert.equal((await validateCsv(text(header, legacy), "gnss.csv", header, true)).rows, 1);
  assert.equal((await validateCsv(text(extended, horizontal), "gnss.csv", header, true)).rows, 1);
});

test("generic validator accepts absent velocity without inventing components", async () => {
  const row = horizontal.slice();
  for (const index of [4, 5, 6, 10, 11, 12]) row[index] = "NaN";
  row[14] = 0;
  assert.equal((await validateCsv(text(extended, row), "gnss.csv", header, true)).rows, 1);
});

test("generic validator identifies independent heading by its column name", async () => {
  const base = header.split(",").slice(0, 13);
  const values = horizontal.slice(0, 13);
  for (const [fields, angles] of [
    [[], []],
    [["course_rad"], ["NaN"]],
    [["independent_heading_rad"], [0]],
    [["independent_heading_rad", "course_rad"], ["NaN", 1.2]],
    [["vel_cov_ne_m2ps2", "vel_cov_nd_m2ps2", "vel_cov_ed_m2ps2", "independent_heading_rad"], [0.1, 0, 0, "NaN"]],
  ]) {
    assert.equal((await validateCsv(text([...base, ...fields].join(","), [...values, ...angles]), "gnss.csv", header, true)).rows, 1);
  }
  for (const fields of [["heading_rad", "course_rad"], ["independent_heading_rad", "independent_heading_rad"]]) {
    await assert.rejects(validateCsv(text([...base, ...fields].join(","), [...values, 0, 0]), "gnss.csv", header, true), /header mismatch/);
  }
});

test("optional velocity does not weaken position, covariance or finite-value checks", async () => {
  for (const [index, value] of [[0, "NaN"], [1, "NaN"], [7, "NaN"], [14, "NaN"], [4, "Infinity"]]) {
    const row = horizontal.slice();
    row[index] = value;
    await assert.rejects(validateCsv(text(extended, row), "gnss.csv", header, true), /not finite/);
  }
  await assert.rejects(
    validateCsv(text(`${header},vel_cov_ne_m2ps2`, horizontal.slice(0, 15)), "gnss.csv", header, true),
    /header mismatch/,
  );
});
