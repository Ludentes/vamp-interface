import type { Lang } from "./types";

export const UI = {
  en: {
    title: "Music theory playground",
    otherLanguage: "Русский",
    loading: "Loading the song. Play and the variants work once it is loaded.",
    noSong: (id: string) => `The song "${id}" could not be loaded.`,
    noAudio: "No variant of this song could be loaded.",
    broken: (names: string) => `Could not load: ${names}. The other variants work.`,
    play: "Play",
    pause: "Pause",
    position: "Position in the song",
    bar: (n: number, total: number) => `Bar ${n} of ${total}`,
    variants: "Variants",
    loop: "Loop",
    fromBar: "From bar",
    toBar: "To bar",
    loopOn: "Loop these bars",
    loopOff: "Stop looping",
    badLoop: (total: number) => `Choose bars from 1 to ${total}, the first not after the last.`,
    voice: "Voice volume",
    band: "Band volume",
  },
  ru: {
    title: "Площадка теории музыки",
    otherLanguage: "English",
    loading: "Песня загружается. Кнопки заработают после загрузки.",
    noSong: (id: string) => `Не удалось загрузить песню «${id}».`,
    noAudio: "Не удалось загрузить ни один вариант этой песни.",
    broken: (names: string) => `Не загрузилось: ${names}. Остальные варианты работают.`,
    play: "Играть",
    pause: "Пауза",
    position: "Место в песне",
    bar: (n: number, total: number) => `Такт ${n} из ${total}`,
    variants: "Варианты",
    loop: "Повтор",
    fromBar: "С такта",
    toBar: "По такт",
    loopOn: "Повторять эти такты",
    loopOff: "Не повторять",
    badLoop: (total: number) => `Выберите такты от 1 до ${total}, первый не позже последнего.`,
    voice: "Громкость голоса",
    band: "Громкость ансамбля",
  },
} satisfies Record<Lang, unknown>;

export function initialLang(): Lang {
  return navigator.language?.toLowerCase().startsWith("ru") ? "ru" : "en";
}
