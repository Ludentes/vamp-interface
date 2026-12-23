import type { Lesson } from "../types";
import { parseLesson } from "./parseLesson";

async function read(url: string) {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`${url}: HTTP ${response.status}`);
  return response.json();
}

/** Every lesson of the index that loads, and the ids of those that do not. */
export async function loadLessons(): Promise<{ lessons: { id: string; lesson: Lesson }[]; lost: string[] }> {
  const ids: string[] = await read("lessons/index.json");
  const results = await Promise.allSettled(ids.map(async (id) => ({ id, lesson: parseLesson(await read(`lessons/${id}.json`)) })));
  const lessons: { id: string; lesson: Lesson }[] = [];
  const lost: string[] = [];
  results.forEach((result, i) => {
    if (result.status === "fulfilled") lessons.push(result.value);
    else {
      console.error(result.reason);
      lost.push(ids[i]);
    }
  });
  return { lessons, lost };
}
