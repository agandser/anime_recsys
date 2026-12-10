import { useCallback, useEffect, useState } from "react";
import type { Anime, Profile } from "./types";

const KEY = "anime-recsys:profile";

// The profile lives in the browser: the API is stateless and needs no accounts.
export function useProfile() {
  const [profile, setProfile] = useState<Profile>(() => {
    try {
      return JSON.parse(localStorage.getItem(KEY) ?? "{}") as Profile;
    } catch {
      return {};
    }
  });

  useEffect(() => {
    localStorage.setItem(KEY, JSON.stringify(profile));
  }, [profile]);

  const rate = useCallback((anime: Pick<Anime, "anime_id" | "title" | "cover_url">, rating: number) => {
    setProfile((p) => ({
      ...p,
      [anime.anime_id]: { rating, title: anime.title, cover_url: anime.cover_url },
    }));
  }, []);

  const remove = useCallback((id: number) => {
    setProfile((p) => {
      const next = { ...p };
      delete next[id];
      return next;
    });
  }, []);

  const replace = useCallback((p: Profile) => setProfile(p), []);

  return { profile, rate, remove, replace };
}
