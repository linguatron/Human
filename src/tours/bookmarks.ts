/**
 * Bookmark list persisted in localStorage (key `hv-bookmarks`). The stored JSON is untrusted: it is
 * re-parsed with views.ts parseBookmarks() (validation, clamping, unique ids) on every load.
 */
import {
  MAX_BOOKMARKS, cleanName, newBookmarkId, normalizeView, parseBookmarks, serializeBookmarks,
  type Bookmark, type SavedView,
} from './views';

export interface KeyValueStore {
  get(key: string): string | null;
  set(key: string, value: string): void;
}

export const BOOKMARKS_KEY = 'hv-bookmarks';

export class BookmarkStore {
  private items: Bookmark[];

  constructor(private readonly storage: KeyValueStore, private readonly key = BOOKMARKS_KEY) {
    this.items = parseBookmarks(storage.get(key));
  }

  /** Re-read (another tab may have changed the list). */
  reload(): void {
    this.items = parseBookmarks(this.storage.get(this.key));
  }

  list(): Bookmark[] {
    return this.items.slice();
  }

  get(id: string): Bookmark | null {
    return this.items.find((b) => b.id === id) ?? null;
  }

  /** Save a view; the oldest bookmark is dropped beyond MAX_BOOKMARKS. */
  add(view: SavedView, name: string, now = Date.now()): Bookmark {
    this.reload();
    const ids = new Set(this.items.map((b) => b.id));
    let id = newBookmarkId(now);
    while (ids.has(id)) id = newBookmarkId(now);
    const b: Bookmark = { ...normalizeView(view), id, name: cleanName(name), created: now };
    this.items.push(b);
    if (this.items.length > MAX_BOOKMARKS) this.items.splice(0, this.items.length - MAX_BOOKMARKS);
    this.persist();
    return b;
  }

  rename(id: string, name: string): void {
    this.reload();
    const b = this.items.find((x) => x.id === id);
    if (!b) return;
    b.name = cleanName(name, b.name);
    this.persist();
  }

  remove(id: string): void {
    this.reload();
    this.items = this.items.filter((b) => b.id !== id);
    this.persist();
  }

  private persist(): void {
    this.storage.set(this.key, serializeBookmarks(this.items));
  }
}
