/** Shared language code & label utilities across main window and subtitle overlay. */

export const LANG_OPTIONS = [
  "English",
  "Dutch",
  "Spanish",
  "French",
  "German",
  "Italian",
  "Portuguese",
  "Polish",
  "Russian",
  "Ukrainian",
  "Turkish",
  "Arabic",
  "Hindi",
  "Chinese (Simplified)",
  "Chinese (Traditional)",
  "Japanese",
  "Korean",
  "Indonesian",
  "Vietnamese",
  "Thai",
];

export const SOURCE_LANG_OPTIONS: { label: string; code: string }[] = [
  { label: "Auto-detect (multilingual)", code: "multi" },
  { label: "Dutch", code: "nl" },
  { label: "Flemish (Belgian Dutch)", code: "nl-BE" },
  { label: "English", code: "en" },
  { label: "German", code: "de" },
  { label: "French", code: "fr" },
  { label: "Spanish", code: "es" },
  { label: "Italian", code: "it" },
  { label: "Portuguese", code: "pt" },
  { label: "Polish", code: "pl" },
  { label: "Russian", code: "ru" },
  { label: "Hindi", code: "hi" },
  { label: "Japanese", code: "ja" },
];

export const ALLOWED_LANG_CHIPS: { code: string; short: string; label: string }[] = [
  { code: "nl", short: "NL", label: "Dutch" },
  { code: "en", short: "EN", label: "English" },
  { code: "de", short: "DE", label: "German" },
  { code: "fr", short: "FR", label: "French" },
  { code: "es", short: "ES", label: "Spanish" },
  { code: "it", short: "IT", label: "Italian" },
  { code: "pt", short: "PT", label: "Portuguese" },
];

const LANG_MAP: Record<string, string> = {
  multi: "AUTO",
  auto: "AUTO",
  nl: "NL",
  "nl-be": "NL",
  en: "EN",
  de: "DE",
  fr: "FR",
  es: "ES",
  it: "IT",
  pt: "PT",
  pl: "PL",
  ru: "RU",
  uk: "UA",
  ua: "UA",
  tr: "TR",
  ar: "AR",
  hi: "HI",
  zh: "ZH",
  ja: "JA",
  ko: "KO",
  id: "ID",
  vi: "VI",
  th: "TH",
  english: "EN",
  dutch: "NL",
  flemish: "NL",
  german: "DE",
  french: "FR",
  spanish: "ES",
  italian: "IT",
  portuguese: "PT",
  polish: "PL",
  russian: "RU",
  ukrainian: "UA",
  turkish: "TR",
  arabic: "AR",
  hindi: "HI",
  "chinese (simplified)": "ZH",
  "chinese (traditional)": "ZH",
  chinese: "ZH",
  mandarin: "ZH",
  japanese: "JA",
  korean: "KO",
  indonesian: "ID",
  vietnamese: "VI",
  thai: "TH",
};

export function langShort(name: string | undefined | null, fallback = "EN"): string {
  if (!name) return fallback;
  const key = name.trim().toLowerCase();
  if (!key) return fallback;
  if (LANG_MAP[key]) return LANG_MAP[key];
  const base = key.split("-")[0];
  if (LANG_MAP[base]) return LANG_MAP[base];
  return (
    name
      .replace(/[^A-Za-z]/g, "")
      .slice(0, 2)
      .toUpperCase() || fallback
  );
}
