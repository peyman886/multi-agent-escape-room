/**
 * Mirror of src/escape_room/world.py for drawing (the Python file is the source of truth).
 * Grid positions follow the figure of the brief: north is up, east is right.
 */

export type Direction = "north" | "south" | "east" | "west";

export type RoomInfo = { id: string; fa: string; en: string; col: number; row: number };
export type PassageInfo = { a: string; b: string; dir: Direction; key?: "brass_key" | "silver_key" };

export const ROOMS: RoomInfo[] = [
  { id: "exit", fa: "خروج", en: "Exit", col: 2, row: 0 },
  { id: "study", fa: "اتاق مطالعه", en: "Study", col: 0, row: 1 },
  { id: "storage", fa: "انبار", en: "Storage", col: 1, row: 1 },
  { id: "gallery", fa: "نگارخانه", en: "Gallery", col: 2, row: 1 },
  { id: "library", fa: "کتابخانه", en: "Library", col: 0, row: 2 },
  { id: "central_hall", fa: "تالار مرکزی", en: "Central hall", col: 1, row: 2 },
  { id: "kitchen", fa: "آشپزخانه", en: "Kitchen", col: 2, row: 2 },
  { id: "entrance", fa: "ورودی", en: "Entrance", col: 1, row: 3 },
];

export const PASSAGES: PassageInfo[] = [
  { a: "entrance", dir: "north", b: "central_hall" },
  { a: "central_hall", dir: "west", b: "library" },
  { a: "central_hall", dir: "east", b: "kitchen" },
  { a: "library", dir: "north", b: "study" },
  { a: "kitchen", dir: "north", b: "gallery", key: "brass_key" },
  { a: "study", dir: "east", b: "storage", key: "silver_key" },
  { a: "storage", dir: "east", b: "gallery" },
  { a: "gallery", dir: "north", b: "exit" },
];

/** Hidden placement: drawn only in the "ground truth" view, never as agent knowledge. */
export const PLACEMENT: Record<string, { id: string; type: "key" | "clue" }[]> = {
  library: [{ id: "brass_key", type: "key" }, { id: "clue_library", type: "clue" }],
  kitchen: [{ id: "clue_kitchen", type: "clue" }],
  study: [{ id: "silver_key", type: "key" }, { id: "clue_study", type: "clue" }],
  gallery: [{ id: "clue_gallery", type: "clue" }],
};

export const passageId = (p: PassageInfo) => [p.a, p.b].sort().join("|");
export const roomById = (id: string) => ROOMS.find((r) => r.id === id);
export const roomFa = (id: string) => roomById(id)?.fa ?? id;

export function neighbour(room: string, dir: string): string | undefined {
  const opposite: Record<string, Direction> = { north: "south", south: "north", east: "west", west: "east" };
  for (const p of PASSAGES) {
    if (p.a === room && p.dir === dir) return p.b;
    if (p.b === room && opposite[p.dir] === dir) return p.a;
  }
  return undefined;
}
