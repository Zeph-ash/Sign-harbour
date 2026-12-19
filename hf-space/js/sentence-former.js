const GRAMMAR_RULES = [
  { seq: ['HOW', 'ARE', 'YOU'], phrase: 'How are you?' },
  { seq: ['I', 'AM', 'FINE'], phrase: 'I am fine' },
  { seq: ['THANK', 'YOU'], phrase: 'Thank you' },
  { seq: ['COME', 'HERE'], phrase: 'Come here' },
  { seq: ['I', 'NEED'], phrase: 'I need' },
  { seq: ['I', 'AM'], phrase: 'I am' },
];

const WORD_MAP = {
  I_LOVE_YOU: 'I love you',
  HOW_ARE_YOU: 'How are you?',
  ROCK: 'Rock on!',
  GOOD: 'Good',
  BAD: 'Bad',
  I: 'I',
  YOU: 'You',
  GO: 'Go',
  WHAT: 'What?',
  PROMISE: 'I promise',
  NO: 'No',
  VICTORY: 'Victory!',
  CALL: 'Call me',
  WATER: 'Water',
  THREE: 'Three',
  STOP: 'Stop',
  HELLO: 'Hello',
  BYE: 'Goodbye',
  PLEASE: 'Please',
  HI: 'Hi',
  THANK_YOU: 'Thank you',
  WAIT: 'Wait',
  FOUR: 'Four',
  YES: 'Yes',
  SORRY: 'Sorry',
  FIST: 'Yes',
  HELP: 'Help!',
  PAIN: 'I am in pain',
  EMERGENCY: 'Emergency!',
  SCHOOL: 'School',
  OK_SIGN: 'OK',
  OKAY: 'Okay',
  I_AM_FINE: 'I am fine',
  COME_HERE: 'Come here',
  NAME: 'My name is',
  WASHROOM: 'I need the washroom',
};

export class SentenceFormer {
  constructor({
    timeFn = null,
    bufferDuration = 10.0,
    gestureHoldTime = 0.2,
    pauseThreshold = 0.5,
    minConfidence = 0.45,
  } = {}) {
    this._time = timeFn || (() => Date.now() / 1000);
    this.bufferDuration = bufferDuration;
    this.gestureHoldTime = gestureHoldTime;
    this.pauseThreshold = pauseThreshold;
    this.minConfidence = minConfidence;

    this.isRecording = false;
    this.recordingStartTime = null;
    this.lastCompletedSentence = '';

    this.candidateGesture = null;
    this.candidateStartTime = null;
    this.currentHoldConfirmed = false;
    this.noGestureSince = null;

    this.confirmedGestures = [];
  }

  _resetHoldState() {
    this.candidateGesture = null;
    this.candidateStartTime = null;
    this.currentHoldConfirmed = false;
    this.noGestureSince = null;
  }

  startRecording() {
    this.isRecording = true;
    this.recordingStartTime = this._time();
    this.lastCompletedSentence = '';
    this.confirmedGestures = [];
    this._resetHoldState();
  }

  stopRecording() {
    if (!this.isRecording) return this.lastCompletedSentence;
    this.isRecording = false;
    this._resetHoldState();
    const sentence = this.formSentence();
    this.lastCompletedSentence = sentence;
    return sentence;
  }

  checkTimeout() {
    if (!this.isRecording || this.recordingStartTime === null) return null;
    const elapsed = Math.max(0.0, this._time() - this.recordingStartTime);
    if (elapsed >= this.bufferDuration) {
      const sentence = this.stopRecording();
      return {
        isRecording: false,
        gestures: [...this.confirmedGestures],
        sentence,
        elapsedTime: elapsed,
        completed: true,
      };
    }
    return null;
  }

  notifyNoGesture() {
    if (!this.isRecording) {
      return { isRecording: false, gestures: [], elapsedTime: 0.0, completed: false };
    }
    const timeout = this.checkTimeout();
    if (timeout) return timeout;

    const now = this._time();
    if (this.noGestureSince === null) {
      this.noGestureSince = now;
    }
    if (now - this.noGestureSince >= this.pauseThreshold) {
      this.candidateGesture = null;
      this.candidateStartTime = null;
      this.currentHoldConfirmed = false;
    }

    return {
      isRecording: true,
      gestures: [...this.confirmedGestures],
      elapsedTime: Math.max(0.0, now - this.recordingStartTime),
      currentGesture: null,
      completed: false,
    };
  }

  addGesture(gesture, confidence) {
    if (!this.isRecording) {
      return { isRecording: false, gestures: [], elapsedTime: 0.0, completed: false };
    }
    const timeout = this.checkTimeout();
    if (timeout) return timeout;

    if (!gesture || confidence < this.minConfidence) {
      return this.notifyNoGesture();
    }

    const now = this._time();
    this.noGestureSince = null;

    if (gesture === this.candidateGesture) {
      if (!this.currentHoldConfirmed && now - this.candidateStartTime >= this.gestureHoldTime) {
        this.confirmedGestures.push(gesture);
        this.currentHoldConfirmed = true;
      }
    } else {
      this.candidateGesture = gesture;
      this.candidateStartTime = now;
      this.currentHoldConfirmed = false;
      if (this.gestureHoldTime <= 0.0) {
        this.confirmedGestures.push(gesture);
        this.currentHoldConfirmed = true;
      }
    }

    return {
      isRecording: true,
      gestures: [...this.confirmedGestures],
      elapsedTime: Math.max(0.0, now - this.recordingStartTime),
      currentGesture: gesture,
      completed: false,
    };
  }

  formSentence() {
    if (this.confirmedGestures.length === 0) return '';
    const gestures = [...this.confirmedGestures];
    const words = [];
    let spellingBuffer = [];
    let i = 0;

    const flushSpelling = () => {
      if (spellingBuffer.length > 0) {
        const spelled = spellingBuffer.join('');
        words.push(spelled[0].toUpperCase() + spelled.slice(1).toLowerCase());
        spellingBuffer = [];
      }
    };

    while (i < gestures.length) {
      let matched = null;
      for (const rule of GRAMMAR_RULES) {
        const n = rule.seq.length;
        if (i + n <= gestures.length && rule.seq.every((tok, idx) => gestures[i + idx] === tok)) {
          matched = rule;
          break;
        }
      }
      if (matched) {
        flushSpelling();
        words.push(matched.phrase);
        i += matched.seq.length;
        continue;
      }

      const g = gestures[i];
      if (g.length === 1 && /^[a-zA-Z]$/.test(g)) {
        spellingBuffer.push(g);
      } else {
        flushSpelling();
        if (g in WORD_MAP) {
          words.push(WORD_MAP[g]);
        } else {
          words.push(
            g
              .replace(/_/g, ' ')
              .toLowerCase()
              .replace(/\b\w/g, (c) => c.toUpperCase())
          );
        }
      }
      i += 1;
    }
    flushSpelling();
    if (words.length === 0) return '';
    return this._applyGrammar(words);
  }

  _applyGrammar(words) {
    const tokens = words.map((w) => w.trim()).filter(Boolean);
    if (tokens.length === 0) return '';
    let sentence = tokens.join(' ');
    sentence = sentence[0].toUpperCase() + sentence.slice(1);
    const lastChar = sentence[sentence.length - 1];
    if (!['.', '!', '?'].includes(lastChar)) {
      const firstWord = tokens[0].toLowerCase().replace(/[.!?]+$/g, '');
      const hasQuestion =
        ['how', 'what', 'where', 'when', 'why', 'who'].includes(firstWord) ||
        tokens.some((t) => t.endsWith('?'));
      sentence += hasQuestion ? '?' : '.';
    }
    return sentence.trim();
  }

  undoLast() {
    if (this.confirmedGestures.length === 0) return null;
    const removed = this.confirmedGestures.pop();
    if (!this.isRecording) {
      this.lastCompletedSentence = this.confirmedGestures.length > 0 ? this.formSentence() : '';
    }
    return removed;
  }

  getProgress() {
    const completion = this.checkTimeout();
    if (!this.isRecording || this.recordingStartTime === null) {
      return {
        isRecording: false,
        progress: 0.0,
        elapsed: 0.0,
        remaining: this.bufferDuration,
        completion,
      };
    }
    const elapsed = Math.max(0.0, this._time() - this.recordingStartTime);
    const progress = this.bufferDuration > 0 ? Math.min(elapsed / this.bufferDuration, 1.0) : 1.0;
    return {
      isRecording: true,
      progress,
      elapsed,
      remaining: Math.max(0.0, this.bufferDuration - elapsed),
      completion: null,
    };
  }

  clear() {
    this.confirmedGestures = [];
    this.lastCompletedSentence = '';
    this.isRecording = false;
    this.recordingStartTime = null;
    this._resetHoldState();
  }
}
