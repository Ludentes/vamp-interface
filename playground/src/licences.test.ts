import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { expect, it } from "vitest";

it("licences.txt covers every library the page is built from, at its installed version", () => {
  const text = readFileSync("public/licences.txt", "utf8");
  const listed = JSON.parse(execFileSync("pnpm", ["licenses", "list", "--prod", "--json"], { encoding: "utf8" }));
  const packages = (Object.values(listed).flat() as { name: string; versions: string[] }[])
    .filter(({ name }) => !name.startsWith("@types/"))
    .flatMap(({ name, versions }) => versions.map((version) => `${name} ${version} (`));
  for (const name of ["tailwindcss", "tw-animate-css", "shadcn"]) {
    const { version } = JSON.parse(readFileSync(`node_modules/${name}/package.json`, "utf8")) as { version: string };
    packages.push(`${name} ${version} (`);
  }
  expect(packages.length).toBeGreaterThan(20);
  expect(packages.filter((label) => !text.includes(label)), "run pnpm licences").toEqual([]);
});
