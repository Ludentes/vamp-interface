/// <reference types="vitest/config" />
import { rmSync } from "node:fs";
import { fileURLToPath } from "node:url";
import tailwindcss from "@tailwindcss/vite";
import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

/** test-jazz is the tests' song: the dev server serves it, a built site does not carry it. */
const withoutTestSong = {
  name: "without-test-song",
  apply: "build" as const,
  closeBundle: () => rmSync(fileURLToPath(new URL("./dist/songs/test-jazz", import.meta.url)), { recursive: true, force: true }),
};

export default defineConfig({
  // Relative asset paths: the built folder runs from any static host or subfolder.
  base: "./",
  plugins: [react(), tailwindcss(), withoutTestSong],
  resolve: { alias: { "@": fileURLToPath(new URL("./src", import.meta.url)) } },
  test: { include: ["src/**/*.test.{ts,tsx}"] },
});
