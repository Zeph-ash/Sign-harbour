export const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

export const FINGERTIPS = [
  [4, 'thumb'],
  [8, 'index'],
  [12, 'middle'],
  [16, 'ring'],
  [20, 'pinky'],
];

const WRIST = 0;
const THUMB_MCP = 2;
const THUMB_IP = 3;
const THUMB_TIP = 4;
const INDEX_MCP = 5;
const INDEX_PIP = 6;
const INDEX_TIP = 8;
const MIDDLE_MCP = 9;
const MIDDLE_PIP = 10;
const MIDDLE_TIP = 12;
const RING_MCP = 13;
const RING_PIP = 14;
const RING_TIP = 16;
const PINKY_MCP = 17;
const PINKY_PIP = 18;
const PINKY_TIP = 20;

const MOTION_THRESHOLD = 0.015;
export const HF_CONFIDENCE_THRESHOLD = 0.45;
export const HF_CROP_PADDING = 40;

export function dist2d(p1, p2) {
  return Math.hypot(p1.x - p2.x, p1.y - p2.y);
}

export function angleDeg(p1, p2, p3) {
  const v1x = p1.x - p2.x;
  const v1y = p1.y - p2.y;
  const v2x = p3.x - p2.x;
  const v2y = p3.y - p2.y;
  const mag1 = Math.hypot(v1x, v1y);
  const mag2 = Math.hypot(v2x, v2y);
  if (mag1 * mag2 === 0) return 0;
  const cosAngle = Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / (mag1 * mag2)));
  return (Math.acos(cosAngle) * 180) / Math.PI;
}

function isFingerExtended(landmarks, mcp, pip, tip) {
  const tipPt = landmarks[tip];
  const pipPt = landmarks[pip];
  const wristPt = landmarks[WRIST];
  const mcpPt = landmarks[mcp];

  const tipToWrist = dist2d(tipPt, wristPt);
  const pipToWrist = dist2d(pipPt, wristPt);
  const mcpToWrist = dist2d(mcpPt, wristPt);

  const isExtended = tipToWrist > pipToWrist * 1.15;
  const tipToMcp = dist2d(tipPt, mcpPt);
  const isNotCurled = tipToMcp > mcpToWrist * 0.4;
  return isExtended && isNotCurled;
}

function isThumbExtended(landmarks) {
  const thumbTip = landmarks[THUMB_TIP];
  const thumbIp = landmarks[THUMB_IP];
  const thumbMcp = landmarks[THUMB_MCP];
  const indexMcp = landmarks[INDEX_MCP];
  const pinkyMcp = landmarks[PINKY_MCP];
  const wrist = landmarks[WRIST];

  let handScale = dist2d(indexMcp, pinkyMcp);
  if (handScale === 0) handScale = 1.0;

  const isSpread = dist2d(thumbTip, indexMcp) > handScale * 0.8;
  const isStraight = angleDeg(thumbMcp, thumbIp, thumbTip) > 150;
  const isOutward = dist2d(thumbTip, wrist) > dist2d(thumbIp, wrist);
  return isSpread && (isStraight || isOutward);
}

export function calculateHandFeatures(landmarks) {
  const fingerStates = {
    thumb: isThumbExtended(landmarks),
    index: isFingerExtended(landmarks, INDEX_MCP, INDEX_PIP, INDEX_TIP),
    middle: isFingerExtended(landmarks, MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    ring: isFingerExtended(landmarks, RING_MCP, RING_PIP, RING_TIP),
    pinky: isFingerExtended(landmarks, PINKY_MCP, PINKY_PIP, PINKY_TIP),
  };

  const extendedCount = Object.values(fingerStates).filter(Boolean).length;
  const palmIndices = [0, 5, 9, 13, 17];
  const palmX = palmIndices.reduce((acc, idx) => acc + landmarks[idx].x, 0) / palmIndices.length;
  const palmY = palmIndices.reduce((acc, idx) => acc + landmarks[idx].y, 0) / palmIndices.length;
  const palmPt = { x: palmX, y: palmY };

  const tipIndices = [4, 8, 12, 16, 20];
  const openness =
    tipIndices.reduce((acc, idx) => acc + dist2d(landmarks[idx], palmPt), 0) / tipIndices.length;

  return {
    finger_states: fingerStates,
    extended_count: extendedCount,
    palm_center: [palmX, palmY],
    openness,
    wrist: [landmarks[WRIST].x, landmarks[WRIST].y],
    fingertips: {
      thumb: [landmarks[THUMB_TIP].x, landmarks[THUMB_TIP].y],
      index: [landmarks[INDEX_TIP].x, landmarks[INDEX_TIP].y],
      middle: [landmarks[MIDDLE_TIP].x, landmarks[MIDDLE_TIP].y],
      ring: [landmarks[RING_TIP].x, landmarks[RING_TIP].y],
      pinky: [landmarks[PINKY_TIP].x, landmarks[PINKY_TIP].y],
    },
  };
}

export function computeHandsBbox(handsData, width, height, padding = HF_CROP_PADDING) {
  if (!handsData || handsData.length === 0 || width <= 0 || height <= 0) {
    return null;
  }

  const xs = [];
  const ys = [];
  for (const hand of handsData) {
    for (const lm of hand.landmarks || []) {
      xs.push(lm.x * width);
      ys.push(lm.y * height);
    }
  }
  if (xs.length === 0 || ys.length === 0) return null;

  let xMin = Math.max(0, Math.floor(Math.min(...xs)) - padding);
  let yMin = Math.max(0, Math.floor(Math.min(...ys)) - padding);
  let xMax = Math.min(width, Math.floor(Math.max(...xs)) + padding);
  let yMax = Math.min(height, Math.floor(Math.max(...ys)) + padding);

  const boxW = xMax - xMin;
  const boxH = yMax - yMin;
  if (boxW <= 0 || boxH <= 0) return null;

  if (boxW < boxH) {
    const diff = Math.floor((boxH - boxW) / 2);
    xMin = Math.max(0, xMin - diff);
    xMax = Math.min(width, xMax + diff);
  } else if (boxH < boxW) {
    const diff = Math.floor((boxW - boxH) / 2);
    yMin = Math.max(0, yMin - diff);
    yMax = Math.min(height, yMax + diff);
  }

  return [xMin, yMin, xMax, yMax];
}

export class BrowserHandProcessor {
  constructor(smoothingFactor = 0.4) {
    this.smoothingFactor = smoothingFactor;
    this.prevLandmarks = [null, null];
  }

  resetSmoothing() {
    this.prevLandmarks = [null, null];
  }

  processResults(mpResults, smooth = true) {
    const hands = [];
    const rawHands = mpResults?.landmarks || [];
    const handednessList = mpResults?.handedness || [];

    for (let idx = 0; idx < rawHands.length; idx += 1) {
      const lmRaw = rawHands[idx];
      if (!lmRaw || lmRaw.length < 21) continue;

      let handLabel = 'Right';
      let confidence = 0.9;
      if (handednessList[idx] && handednessList[idx][0]) {
        handLabel = handednessList[idx][0].categoryName || 'Right';
        confidence = handednessList[idx][0].score ?? 0.9;
      }

      let lmList = lmRaw.map((lm) => ({ x: lm.x, y: lm.y, z: lm.z ?? 0 }));
      if (smooth && idx < 2) {
        lmList = this._smoothLandmarks(lmList, idx);
      }

      hands.push({
        label: handLabel,
        confidence,
        landmarks: lmList,
        features: calculateHandFeatures(lmList),
      });
    }

    if (smooth && hands.length === 0) {
      this.prevLandmarks = [null, null];
    }
    return hands;
  }

  _smoothLandmarks(landmarks, handIdx) {
    if (!this.prevLandmarks[handIdx]) {
      this.prevLandmarks[handIdx] = landmarks;
      return landmarks;
    }
    const alpha = this.smoothingFactor;
    const prevList = this.prevLandmarks[handIdx];
    const smoothed = landmarks.map((lm, i) => ({
      x: alpha * lm.x + (1 - alpha) * prevList[i].x,
      y: alpha * lm.y + (1 - alpha) * prevList[i].y,
      z: alpha * lm.z + (1 - alpha) * prevList[i].z,
    }));
    this.prevLandmarks[handIdx] = smoothed;
    return smoothed;
  }
}

export class GestureRecognizer {
  constructor() {
    this.mode = 'ai_isl';
    this.gestureHistory = [];
    this.historySize = 3;
    this.twoHandHistory = [];
  }

  setMode(modeStr) {
    if (['ai_isl', 'sentence', 'alphabet', 'numbers'].includes(modeStr)) {
      this.mode = modeStr;
    } else {
      this.mode = 'ai_isl';
    }
    this.gestureHistory = [];
    this.twoHandHistory = [];
  }

  _pattern(fingers) {
    return (
      (fingers.thumb ? 'T' : '_') +
      (fingers.index ? 'I' : '_') +
      (fingers.middle ? 'M' : '_') +
      (fingers.ring ? 'R' : '_') +
      (fingers.pinky ? 'P' : '_')
    );
  }

  _stabilize(gesture, confidence) {
    if (!gesture) {
      this.gestureHistory.push(null);
      if (this.gestureHistory.length > this.historySize) {
        this.gestureHistory.shift();
      }
      const noneCount = this.gestureHistory.filter((g) => g === null).length;
      if (noneCount >= 2) {
        this.gestureHistory = [];
      }
      return [null, 0.0];
    }

    this.gestureHistory.push(gesture);
    if (this.gestureHistory.length > this.historySize) {
      this.gestureHistory.shift();
    }

    const validHistory = this.gestureHistory.filter((g) => g !== null);
    if (validHistory.length === 0) return [null, 0.0];

    const gestureCount = validHistory.filter((g) => g === gesture).length;
    if (confidence > 0.85) return [gesture, confidence];
    if (gestureCount >= 2) return [gesture, confidence];
    if (validHistory.length >= 2 && validHistory[validHistory.length - 1] === validHistory[validHistory.length - 2]) {
      return [gesture, confidence];
    }
    if (gestureCount >= 1 && confidence > 0.7) {
      return [gesture, confidence * 0.9];
    }
    return [null, 0.0];
  }

  _hasClappingMotion(palm1, palm2) {
    const dist = Math.hypot(palm1[0] - palm2[0], palm1[1] - palm2[1]);
    this.twoHandHistory.push(dist);
    if (this.twoHandHistory.length > 8) this.twoHandHistory.shift();
    if (this.twoHandHistory.length < 4) return false;

    const deltas = [];
    for (let i = 0; i < this.twoHandHistory.length - 1; i += 1) {
      deltas.push(this.twoHandHistory[i + 1] - this.twoHandHistory[i]);
    }
    const significant = deltas.filter((d) => Math.abs(d) >= MOTION_THRESHOLD);
    if (significant.length < 2) return false;

    const hasClosing = significant.some((d) => d < -MOTION_THRESHOLD);
    const hasOpening = significant.some((d) => d > MOTION_THRESHOLD);
    const minDist = Math.min(...this.twoHandHistory);
    return minDist < 0.25 && hasClosing && hasOpening;
  }

  _recognizeSentence(hand, hand2 = null) {
    if (!hand) return [null, 0.0];
    const f = hand.features;
    const fingers = f.finger_states;
    const [palmX, palmY] = f.palm_center;
    const pat = this._pattern(fingers);
    const ext = f.extended_count;

    if (hand2) {
      const f2 = hand2.features;
      const pat2 = this._pattern(f2.finger_states);
      const ext2 = f2.extended_count;
      const [palm2X, palm2Y] = f2.palm_center;

      if (pat === '_I___' && pat2 === '_I___') {
        return ['PAIN', 0.9];
      }
      if (ext >= 4 && ext2 >= 4) {
        if (this._hasClappingMotion([palmX, palmY], [palm2X, palm2Y])) {
          return ['SCHOOL', 0.86];
        }
        return [null, 0.0];
      }
      return [null, 0.0];
    }

    if (pat === 'TI__P') return ['I_LOVE_YOU', 0.98];
    if (pat === 'T___P') return ['HOW_ARE_YOU', 0.98];
    if (pat === '_I__P') return ['ROCK', 0.95];
    if (pat === 'TI___') return palmY < 0.5 ? ['CALL', 0.92] : ['I', 0.9];

    if (pat === 'T____') {
      const thumbY = f.fingertips.thumb[1];
      return thumbY < palmY ? ['GOOD', 0.96] : ['BAD', 0.85];
    }

    if (pat === '_I___') {
      const wrist = f.wrist;
      const tip = f.fingertips.index;
      const dx = tip[0] - wrist[0];
      const dy = tip[1] - wrist[1];
      if (Math.abs(dx) > Math.abs(dy)) {
        if (dx > 0.1) return ['YOU', 0.92];
        if (dx < -0.1) return ['GO', 0.92];
      } else {
        if (dy < -0.1) {
          return palmY < 0.3 ? ['ONE_FINGER', 0.8] : ['WHAT', 0.88];
        }
        return ['I', 0.94];
      }
      return palmY > 0.5 ? ['I', 0.9] : ['WHAT', 0.85];
    }

    if (pat === '____P') return ['PROMISE', 0.9];

    if (pat === '_IM__') {
      const idxTip = f.fingertips.index;
      const midTip = f.fingertips.middle;
      const tipDist = Math.hypot(idxTip[0] - midTip[0], idxTip[1] - midTip[1]);
      if (tipDist < 0.05) return ['PROMISE', 0.95];
      if (palmY < 0.4) return ['VICTORY', 0.92];
      return ['NO', 0.94];
    }

    if (pat === '_IMR_') {
      return palmY < 0.5 ? ['WATER', 0.95] : ['THREE', 0.9];
    }

    if (pat === 'TIMRP' || pat === '_IMRP') {
      if (palmY < 0.3) return ['STOP', 0.95];
      if (palmY < 0.45) {
        return palmX > 0.35 && palmX < 0.65 ? ['THANK_YOU', 0.9] : ['HELLO', 0.94];
      }
      if (palmY < 0.6) {
        return palmX < 0.4 ? ['BYE', 0.9] : ['HI', 0.85];
      }
      return ['PLEASE', 0.88];
    }

    if (pat === '_____') {
      if (palmY < 0.4) return ['YES', 0.95];
      if (palmX > 0.35 && palmX < 0.65) return ['SORRY', 0.85];
      return ['FIST', 0.88];
    }

    if (pat === 'TIM__') return ['OK_SIGN', 0.88];
    if (pat === 'TIMR_') return ['FOUR_UP', 0.85];
    if (pat === '__MRP') return ['ALIEN', 0.82];
    if (pat === 'T_MRP') return ['OK_SIGN', 0.88];
    if (pat === '_IM_P') return ['WHATEVER', 0.85];
    if (pat === 'TI_RP') return ['SPIDER', 0.82];

    if (ext === 0) return ['FIST', 0.8];
    if (ext === 1) return ['ONE_FINGER', 0.75];
    if (ext === 2) return ['TWO_FINGERS', 0.75];
    if (ext === 3) return ['THREE_FINGERS', 0.75];
    if (ext === 4) return ['FOUR_FINGERS', 0.75];
    return [null, 0.0];
  }

  _isCShape(hand) {
    const lm = hand?.landmarks;
    if (!lm || lm.length <= PINKY_MCP) return false;
    const palmW = dist2d(lm[INDEX_MCP], lm[PINKY_MCP]);
    if (palmW === 0) return false;
    const ratio = dist2d(lm[THUMB_TIP], lm[INDEX_TIP]) / palmW;
    return ratio > 0.4 && ratio < 1.3;
  }

  _disambiguateTI(hand) {
    const lm = hand?.landmarks;
    if (!lm || lm.length <= INDEX_TIP) return [null, 0.0];
    const dx = lm[INDEX_TIP].x - lm[INDEX_MCP].x;
    const dy = lm[INDEX_TIP].y - lm[INDEX_MCP].y;
    if (Math.abs(dx) < 1e-4 && Math.abs(dy) < 1e-4) return [null, 0.0];
    if (dy < 0 && Math.abs(dy) > Math.abs(dx) * 1.25) return ['L', 0.9];
    if (Math.abs(dx) > Math.abs(dy) * 1.25) return ['G', 0.9];
    return [null, 0.0];
  }

  _disambiguateIM(hand) {
    const lm = hand?.landmarks;
    if (!lm || lm.length <= MIDDLE_TIP) return [null, 0.0];
    const dx = lm[INDEX_TIP].x - lm[INDEX_MCP].x;
    const dy = lm[INDEX_TIP].y - lm[INDEX_MCP].y;
    if (Math.abs(dx) < 1e-4 && Math.abs(dy) < 1e-4) return [null, 0.0];
    if (Math.abs(dx) > Math.abs(dy) * 1.25) return ['H', 0.88];
    if (dy < 0 && Math.abs(dy) > Math.abs(dx) * 1.25) {
      const tipDist = dist2d(lm[INDEX_TIP], lm[MIDDLE_TIP]);
      const palmW = Math.max(dist2d(lm[INDEX_MCP], lm[PINKY_MCP]), 1e-4);
      return tipDist / palmW >= 0.45 ? ['V', 0.88] : ['U', 0.88];
    }
    return [null, 0.0];
  }

  _recognizeAlphabet(hand) {
    if (!hand) return [null, 0.0];
    const pat = this._pattern(hand.features.finger_states);

    if ((pat === 'TIMRP' || pat === 'TIMR_' || pat === '_IMRP') && this._isCShape(hand)) {
      return ['C', 0.9];
    }
    if (pat === 'TI___') return this._disambiguateTI(hand);
    if (pat === '_IM__') return this._disambiguateIM(hand);

    const patterns = {
      T____: 'A',
      _IMRP: 'B',
      _I___: 'D',
      _____: 'E',
      __MRP: 'F',
      ____P: 'I',
      TIM__: 'K',
      _IMR_: 'W',
      T___P: 'Y',
    };
    if (pat in patterns) return [patterns[pat], 0.9];
    return [null, 0.0];
  }

  _recognizeNumber(hand, hand2 = null) {
    if (!hand) return [null, 0.0];
    const fingers = hand.features.finger_states;
    const pat = this._pattern(fingers);
    const patterns = {
      _____: '0',
      _I___: '1',
      _IM__: '2',
      _IMR_: '3',
      _IMRP: '4',
      TIMRP: '5',
    };
    if (pat in patterns) return [patterns[pat], 0.95];

    if (hand2) {
      const total = hand.features.extended_count + hand2.features.extended_count;
      if (total >= 6 && total <= 10) return [String(total), 0.9];
    }
    return [String(hand.features.extended_count), 0.75];
  }

  recognize({ handsData, aiResult = null, stabilize = true }) {
    if (!handsData || handsData.length === 0) {
      if (stabilize) {
        this.gestureHistory = [];
        this.twoHandHistory = [];
      }
      return { gesture: null, confidence: 0.0, mode: this.mode, bbox: null, top_k: null, source: 'mediapipe_rules' };
    }

    const rightHand = handsData.find((h) => h.label === 'Right') || null;
    const leftHand = handsData.find((h) => h.label === 'Left') || null;
    let primary = null;
    let secondary = null;
    if (rightHand && leftHand) {
      primary = rightHand;
      secondary = leftHand;
    } else if (rightHand) {
      primary = rightHand;
    } else if (leftHand) {
      primary = leftHand;
    } else {
      primary = handsData[0];
      if (handsData.length > 1) secondary = handsData[1];
    }

    if (!secondary) this.twoHandHistory = [];

    let gesture = null;
    let conf = 0.0;
    let bbox = aiResult?.bbox || null;
    let topK = aiResult?.top_k || null;
    let source = 'mediapipe_rules';

    if (aiResult && ['ai_isl', 'alphabet', 'numbers'].includes(this.mode)) {
      source = 'huggingface_vit';
      if (aiResult.confidence >= HF_CONFIDENCE_THRESHOLD) {
        gesture = aiResult.label;
        conf = aiResult.confidence;
      }
    } else if (this.mode === 'sentence') {
      [gesture, conf] = this._recognizeSentence(primary, secondary);
    } else if (this.mode === 'alphabet' || this.mode === 'ai_isl') {
      [gesture, conf] = this._recognizeAlphabet(primary);
    } else {
      [gesture, conf] = this._recognizeNumber(primary, secondary);
    }

    if (stabilize) {
      [gesture, conf] = this._stabilize(gesture, conf);
    }

    return {
      gesture,
      confidence: conf,
      mode: this.mode,
      bbox,
      top_k: topK,
      source,
    };
  }
}

export function buildGestureGuide() {
  const aiIsl = {};
  for (let n = 1; n <= 9; n += 1) {
    aiIsl[String(n)] = {
      name: `ISL Digit ${n}`,
      description: `Pretrained ViT class "${n}" (1-9)`,
      category: 'ISL Numbers (Pretrained ViT)',
      emoji: '🔢',
    };
  }
  for (const letter of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') {
    aiIsl[letter] = {
      name: `ISL Letter ${letter}`,
      description: `Pretrained ViT class "${letter}" (A-Z, 1 or 2 hands)`,
      category: 'ISL Alphabets (Pretrained ViT)',
      emoji: '🤟',
    };
  }

  const alphabet = {};
  for (const letter of 'ABCDEFGHIJKLMNOPQRSTUVWXYZ') {
    alphabet[letter] = {
      name: letter,
      description: `Letter ${letter} (AI ViT or single-hand fallback)`,
      category: 'Alphabet',
      emoji: '🔤',
    };
  }

  const numbers = {};
  for (let n = 0; n <= 10; n += 1) {
    numbers[String(n)] = {
      name: String(n),
      description: `${n} finger(s)`,
      category: 'Numbers',
      emoji: '🔢',
    };
  }

  return {
    ai_isl: aiIsl,
    sentence: {
      I_LOVE_YOU: { name: 'I Love You', description: '🤟 Thumb + Index + Pinky', category: 'Love', emoji: '🤟' },
      HOW_ARE_YOU: { name: 'How Are You?', description: '🤙 Thumb + Pinky (Shaka)', category: 'Greeting', emoji: '🤙' },
      ROCK: { name: 'Rock On!', description: '🤘 Index + Pinky only', category: 'Fun', emoji: '🤘' },
      GOOD: { name: 'Good / Fine', description: '👍 Only Thumb up', category: 'Response', emoji: '👍' },
      BAD: { name: 'Bad / Thumbs Down', description: '👎 Only Thumb down', category: 'Response', emoji: '👎' },
      I: { name: 'I / Me', description: '👆 Index pointing to self (center)', category: 'Pronoun', emoji: '👆' },
      YOU: { name: 'You', description: '👉 Index pointing right', category: 'Pronoun', emoji: '👉' },
      GO: { name: 'Go', description: '👈 Index pointing left', category: 'Action', emoji: '👈' },
      WHAT: { name: 'What?', description: '☝️ Index up (questioning)', category: 'Question', emoji: '❓' },
      PROMISE: { name: 'Promise', description: '🤙 Only Pinky or crossed fingers', category: 'Trust', emoji: '🤞' },
      NO: { name: 'No / Peace', description: '✌️ Index + Middle', category: 'Response', emoji: '✌️' },
      VICTORY: { name: 'Victory', description: '✌️ Peace sign raised high', category: 'Success', emoji: '✌️' },
      CALL: { name: 'Call / Phone', description: '🤙 Thumb + Index (L shape high)', category: 'Action', emoji: '📞' },
      WATER: { name: 'Water', description: '💧 Index + Middle + Ring (high)', category: 'Needs', emoji: '💧' },
      STOP: { name: 'Stop', description: '✋ All 5 fingers, raised high', category: 'Action', emoji: '✋' },
      HELLO: { name: 'Hello / Hi', description: '👋 Open palm, mid-high position', category: 'Greeting', emoji: '👋' },
      BYE: { name: 'Goodbye', description: '👋 Open palm to the left side', category: 'Greeting', emoji: '👋' },
      HI: { name: 'Hi', description: '✋ Open palm, mid position', category: 'Greeting', emoji: '✋' },
      PLEASE: { name: 'Please', description: '🙏 Open palm, low position', category: 'Request', emoji: '🙏' },
      THANK_YOU: { name: 'Thank You', description: '🙏 Open palm near chin/center', category: 'Gratitude', emoji: '🙏' },
      YES: { name: 'Yes', description: '✊ Closed fist raised high', category: 'Response', emoji: '✊' },
      SORRY: { name: 'Sorry', description: '✊ Closed fist at chest center', category: 'Apology', emoji: '😔' },
      PAIN: { name: 'Pain / Hurt', description: '🤕 Both index fingers pointing', category: 'Needs', emoji: '🤕' },
      SCHOOL: { name: 'School', description: '🏫 Both open palms clapping together', category: 'Places', emoji: '🏫' },
      OK_SIGN: { name: 'OK / Perfect', description: '👌 Thumb + Index + Middle / T_MRP', category: 'Response', emoji: '👌' },
    },
    alphabet,
    numbers,
  };
}
