// Writes public/licences.txt: the licence texts of everything the built page carries. Run `pnpm licences` after a
// change of dependencies.
import { execFileSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { join } from "node:path";

const listed = JSON.parse(execFileSync("pnpm", ["licenses", "list", "--prod", "--json"], { encoding: "utf8" }));
const packages = Object.values(listed).flat()
  .filter(({ name }) => !name.startsWith("@types/")) // types only, nothing of them is served
  .flatMap(({ name, paths }) => paths.map((path) => ({ name, path })));
// Development packages whose CSS, or copied components (shadcn), end up in the page.
for (const name of ["tailwindcss", "tw-animate-css", "shadcn"]) packages.push({ name, path: realpathSync(join("node_modules", name)) });

const seen = new Map(); // licence text -> the packages under it
const without = [];
for (const { name, path } of packages) {
  const { version, license } = JSON.parse(readFileSync(join(path, "package.json"), "utf8"));
  const file = existsSync(path) && readdirSync(path).find((f) => /^(licen[cs]e|copying)/i.test(f));
  const label = `${name} ${version} (${license})`;
  if (!file) {
    without.push(label);
    continue;
  }
  const text = readFileSync(join(path, file), "utf8").trim();
  seen.set(text, [...(seen.get(text) ?? []), label]);
}
const line = "=".repeat(80);
const parts = [...seen].map(([text, names]) => [names.sort().join("\n"), text]).sort(([a], [b]) => (a < b ? -1 : 1));
if (without.length) parts.push([without.sort().join("\n"), "These packages state their licence by name and carry no licence file."]);
writeFileSync("public/licences.txt", parts.map(([names, text]) => `${line}\n${names}\n${line}\n\n${text}\n`).join("\n"));
console.log(`${packages.length} packages, without a licence file: ${without.join(", ") || "none"}`);
