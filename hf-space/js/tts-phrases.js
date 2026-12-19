const LANG_CODES = {
  en: 'en',
  English: 'en',
  hi: 'hi',
  Hindi: 'hi',
  ta: 'ta',
  Tamil: 'ta',
};

const TRANSLATIONS = {
  hi: {
    hello: 'नमस्ते',
    hi: 'नमस्ते',
    goodbye: 'अलविदा',
    'thank you': 'धन्यवाद',
    please: 'कृपया',
    sorry: 'माफ़ कीजिए',
    yes: 'हाँ',
    no: 'नहीं',
    help: 'मदद',
    emergency: 'आपातकाल',
    doctor: 'डॉक्टर',
    hospital: 'अस्पताल',
    police: 'पुलिस',
    water: 'पानी',
    food: 'खाना',
    'i am': 'मैं हूँ',
    'how are you': 'आप कैसे हैं?',
    'i am fine': 'मैं ठीक हूँ',
    stop: 'रुको',
    'come here': 'यहाँ आओ',
    'my name is': 'मेरा नाम है',
    'i need the washroom': 'मुझे शौचालय जाना है',
    'i am in pain': 'मुझे दर्द हो रहा है',
    good: 'अच्छा',
    bad: 'बुरा',
    'i love you': 'मैं तुमसे प्यार करता हूँ',
    'rock on': 'बहुत बढ़िया',
    'i promise': 'मैं वादा करता हूँ',
    victory: 'जीत',
    'call me': 'मुझे फोन करो',
    wait: 'रुको',
    three: 'तीन',
    four: 'चार',
    school: 'स्कूल',
    ok: 'ठीक है',
    okay: 'ठीक है',
  },
  ta: {
    hello: 'வணக்கம்',
    hi: 'வணக்கம்',
    goodbye: 'பிரியாவிடை',
    'thank you': 'நன்றி',
    please: 'தயவுசெய்து',
    sorry: 'மன்னிக்கவும்',
    yes: 'ஆம்',
    no: 'இல்லை',
    help: 'உதவி',
    emergency: 'அவசரநிலை',
    doctor: 'மருத்துவர்',
    hospital: 'மருத்துவமனை',
    police: 'காவல்துறை',
    water: 'தண்ணீர்',
    food: 'உணவு',
    'i am': 'நான்',
    'how are you': 'நீங்கள் எப்படி இருக்கிறீர்கள்?',
    'i am fine': 'நான் நலமாக இருக்கிறேன்',
    stop: 'நிறுத்து',
    'come here': 'இங்கே வா',
    'my name is': 'என் பெயர்',
    'i need the washroom': 'எனக்கு கழிவறை தேவை',
    'i am in pain': 'எனக்கு வலிக்கிறது',
    good: 'நல்லது',
    bad: 'கெட்டது',
    school: 'பள்ளி',
    ok: 'சரி',
    okay: 'சரி',
  },
};

export function resolvePhraseSpeech(text, language) {
  const clean = (text || '').trim();
  const langCode = LANG_CODES[language] || 'en';
  if (!clean) {
    return { status: 'empty', spoken: '', translatedText: '', translationUsed: true, langCode };
  }
  if (langCode === 'en') {
    return { status: 'ready', spoken: clean, translatedText: clean, translationUsed: true, langCode };
  }
  const normalizedKey = clean.replace(/[.!?]+$/g, '').trim().toLowerCase();
  const map = TRANSLATIONS[langCode] || {};
  if (normalizedKey in map) {
    return {
      status: 'ready',
      spoken: clean,
      translatedText: map[normalizedKey],
      translationUsed: true,
      langCode,
    };
  }
  return {
    status: 'ready',
    spoken: clean,
    translatedText: clean,
    translationUsed: false,
    langCode: 'en',
  };
}

export function speakInBrowser(text, language) {
  const resolved = resolvePhraseSpeech(text, language);
  if (resolved.status === 'empty') {
    return resolved;
  }
  if (typeof window === 'undefined' || !('speechSynthesis' in window)) {
    return { ...resolved, status: 'unavailable', error: 'Browser speechSynthesis is unavailable.' };
  }
  try {
    const bcp47 = { en: 'en-IN', hi: 'hi-IN', ta: 'ta-IN' };
    const utter = new SpeechSynthesisUtterance(resolved.translatedText);
    utter.lang = bcp47[resolved.langCode] || 'en-IN';
    window.speechSynthesis.cancel();
    window.speechSynthesis.speak(utter);
    return { ...resolved, status: 'started', error: null };
  } catch (err) {
    return { ...resolved, status: 'error', error: err?.message || 'Speech playback failed.' };
  }
}
