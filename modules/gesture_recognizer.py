"""
Gesture Recognition Module
Combines Hugging Face pretrained ViT classification with MediaPipe rule fallbacks.
"""

from collections import deque
from enum import Enum
import math
import config


class GestureMode(Enum):
    AI_ISL = "ai_isl"
    SENTENCE = "sentence"
    ALPHABET = "alphabet"
    NUMBERS = "numbers"


class GestureRecognizer:
    """
    Hybrid ISL Gesture Recognizer:
    - Uses Hugging Face pretrained ViT (Hemg/Indian-sign-language-classification)
      with MediaPipe hand-crop ROI for 35 ISL signs (1-9, A-Z).
    - Uses MediaPipe geometric/motion rules for Sentence mode and offline
      single-hand Alphabet/Number fallback.
    """

    def __init__(self, hf_classifier=None):
        self.mode = GestureMode.SENTENCE
        self.hf_classifier = hf_classifier
        self.gesture_history = []
        self.history_size = 3
        # Track recent palm centers for two-hand motion gestures (e.g., clapping)
        self._two_hand_history = deque(maxlen=8)

    def set_mode(self, mode_str):
        """Set recognition mode."""
        mode_map = {
            'ai_isl': GestureMode.AI_ISL,
            'sentence': GestureMode.SENTENCE,
            'alphabet': GestureMode.ALPHABET,
            'numbers': GestureMode.NUMBERS,
        }
        self.mode = mode_map.get(mode_str, GestureMode.AI_ISL)
        self.gesture_history = []
        self._two_hand_history.clear()

    def _stabilize(self, gesture, confidence):
        """
        Stabilize gesture detection to reduce flickering.

        Never fabricates a held gesture when the current frame has no recognized
        gesture (gesture is None); clears tracking history promptly on loss.
        """
        if gesture is None:
            self.gesture_history.append(None)
            if len(self.gesture_history) > self.history_size:
                self.gesture_history.pop(0)
            none_count = sum(1 for g in self.gesture_history if g is None)
            if none_count >= 2:
                self.gesture_history = []
            return None, 0.0

        self.gesture_history.append(gesture)
        if len(self.gesture_history) > self.history_size:
            self.gesture_history.pop(0)

        valid_history = [g for g in self.gesture_history if g is not None]
        if not valid_history:
            return None, 0.0

        gesture_count = sum(1 for g in valid_history if g == gesture)

        if confidence > 0.85:
            return gesture, confidence
        if gesture_count >= 2:
            return gesture, confidence
        if len(valid_history) >= 2 and valid_history[-1] == valid_history[-2]:
            return gesture, confidence
        if gesture_count >= 1 and confidence > 0.7:
            return gesture, confidence * 0.9

        return None, 0.0

    def recognize(self, hands_data, raw_frame=None):
        """Recognize gesture from hand data and optional raw BGR frame."""
        if not hands_data:
            self.gesture_history = []
            self._two_hand_history.clear()
            return {'gesture': None, 'confidence': 0.0, 'mode': self.mode.value, 'bbox': None}

        primary = None
        secondary = None

        right_hand = next((h for h in hands_data if h['label'] == 'Right'), None)
        left_hand = next((h for h in hands_data if h['label'] == 'Left'), None)

        if right_hand and left_hand:
            primary = right_hand
            secondary = left_hand
        elif right_hand:
            primary = right_hand
        elif left_hand:
            primary = left_hand
        elif hands_data:
            primary = hands_data[0]
            if len(hands_data) > 1:
                secondary = hands_data[1]

        if not secondary:
            self._two_hand_history.clear()

        bbox = None
        top_k = None
        source = 'mediapipe_rules'

        use_ai = (
            self.hf_classifier is not None
            and self.hf_classifier.is_ready
            and raw_frame is not None
            and self.mode in (GestureMode.AI_ISL, GestureMode.ALPHABET, GestureMode.NUMBERS)
        )

        if use_ai:
            filter_type = None
            if self.mode == GestureMode.ALPHABET:
                filter_type = "alphabet"
            elif self.mode == GestureMode.NUMBERS:
                filter_type = "numbers"

            ai_res = self.hf_classifier.predict_from_frame(
                raw_frame, hands_data=hands_data, filter_type=filter_type
            )
            if ai_res and ai_res['confidence'] >= config.HF_CONFIDENCE_THRESHOLD:
                gesture = ai_res['label']
                conf = ai_res['confidence']
                bbox = ai_res.get('bbox')
                top_k = ai_res.get('top_k')
                source = 'huggingface_vit'
            else:
                bbox = ai_res.get('bbox') if ai_res else None
                gesture, conf = None, 0.0
        elif self.mode == GestureMode.SENTENCE:
            gesture, conf = self._recognize_sentence(primary, secondary)
        elif self.mode in (GestureMode.ALPHABET, GestureMode.AI_ISL):
            gesture, conf = self._recognize_alphabet(primary)
        else:
            gesture, conf = self._recognize_number(primary, secondary)

        gesture, conf = self._stabilize(gesture, conf)

        return {
            'gesture': gesture,
            'confidence': conf,
            'mode': self.mode.value,
            'bbox': bbox,
            'top_k': top_k,
            'source': source,
        }

    def _pattern(self, fingers):
        """Create 5-char pattern: T=thumb, I=index, M=middle, R=ring, P=pinky."""
        p = ""
        p += "T" if fingers['thumb'] else "_"
        p += "I" if fingers['index'] else "_"
        p += "M" if fingers['middle'] else "_"
        p += "R" if fingers['ring'] else "_"
        p += "P" if fingers['pinky'] else "_"
        return p

    def _has_clapping_motion(self, palm1, palm2):
        """
        Detect repeated horizontal convergence/oscillation of two close palms.
        Static open hands do not qualify as clapping or emergency gestures.
        """
        dist = math.hypot(palm1[0] - palm2[0], palm1[1] - palm2[1])
        self._two_hand_history.append(dist)
        if len(self._two_hand_history) < 4:
            return False

        dists = list(self._two_hand_history)
        deltas = [dists[i + 1] - dists[i] for i in range(len(dists) - 1)]
        significant = [d for d in deltas if abs(d) >= config.MOTION_THRESHOLD]
        if len(significant) < 2:
            return False

        has_closing = any(d < -config.MOTION_THRESHOLD for d in significant)
        has_opening = any(d > config.MOTION_THRESHOLD for d in significant)
        min_dist = min(dists)
        return min_dist < 0.25 and has_closing and has_opening

    def _recognize_sentence(self, hand, hand2=None):
        """
        Recognize daily-life gestures using finger patterns, orientation, and motion.
        Ambiguous static poses return (None, 0.0) instead of guessing an emergency.
        """
        if hand is None:
            return None, 0.0

        f = hand['features']
        fingers = f['finger_states']
        palm_x, palm_y = f['palm_center']

        pat = self._pattern(fingers)
        ext = sum(fingers.values())

        # ========== TWO-HAND GESTURES ==========
        if hand2:
            f2 = hand2['features']
            pat2 = self._pattern(f2['finger_states'])
            ext2 = sum(f2['finger_states'].values())
            palm2_x, palm2_y = f2['palm_center']

            # PAIN - Both index fingers only pointing toward each other
            if pat == "_I___" and pat2 == "_I___":
                return "PAIN", 0.90

            # SCHOOL - Requires close open palms with clapping oscillation over frames.
            # Ambiguous static two open palms return (None, 0.0) rather than EMERGENCY/HELP.
            if ext >= 4 and ext2 >= 4:
                if self._has_clapping_motion((palm_x, palm_y), (palm2_x, palm2_y)):
                    return "SCHOOL", 0.86
                return None, 0.0

            # Other two-hand combinations without explicit disambiguation are unknown
            return None, 0.0

        # ========== UNIQUE 3-FINGER COMBOS ==========
        if pat == "TI__P":
            return "I_LOVE_YOU", 0.98

        # ========== UNIQUE 2-FINGER COMBOS ==========
        if pat == "T___P":
            return "HOW_ARE_YOU", 0.98

        if pat == "_I__P":
            return "ROCK", 0.95

        if pat == "TI___":
            if palm_y < 0.5:
                return "CALL", 0.92
            return "I", 0.90

        # ========== SINGLE FINGER ==========
        if pat == "T____":
            thumb_y = f['fingertips']['thumb'][1]
            if thumb_y < palm_y:
                return "GOOD", 0.96
            return "BAD", 0.85

        if pat == "_I___":
            wrist = f['wrist']
            tip = f['fingertips']['index']
            dx = tip[0] - wrist[0]
            dy = tip[1] - wrist[1]

            if abs(dx) > abs(dy):
                if dx > 0.1:
                    return "YOU", 0.92
                if dx < -0.1:
                    return "GO", 0.92
            else:
                if dy < -0.1:
                    if palm_y < 0.3:
                        return "ONE_FINGER", 0.8
                    return "WHAT", 0.88
                return "I", 0.94

            if palm_y > 0.5:
                return "I", 0.90
            return "WHAT", 0.85

        if pat == "____P":
            return "PROMISE", 0.9

        # ========== TWO FINGERS ==========
        if pat == "_IM__":
            idx_tip = f['fingertips']['index']
            mid_tip = f['fingertips']['middle']
            tip_dist = math.hypot(idx_tip[0] - mid_tip[0], idx_tip[1] - mid_tip[1])

            if tip_dist < 0.05:
                return "PROMISE", 0.95

            if palm_y < 0.4:
                return "VICTORY", 0.92
            return "NO", 0.94

        # ========== THREE FINGERS ==========
        if pat == "_IMR_":
            if palm_y < 0.5:
                return "WATER", 0.95
            return "THREE", 0.9

        # ========== POSITION-BASED (OPEN PALM) ==========
        if pat in ("TIMRP", "_IMRP"):
            if palm_y < 0.3:
                return "STOP", 0.95
            if palm_y < 0.45:
                if 0.35 < palm_x < 0.65:
                    return "THANK_YOU", 0.9
                return "HELLO", 0.94
            if palm_y < 0.6:
                if palm_x < 0.4:
                    return "BYE", 0.9
                return "HI", 0.85
            return "PLEASE", 0.88

        # ========== FIST (ALL CLOSED) ==========
        if pat == "_____":
            if palm_y < 0.4:
                return "YES", 0.95
            if 0.35 < palm_x < 0.65:
                return "SORRY", 0.85
            return "FIST", 0.88

        # ========== OTHER PATTERNS ==========
        if pat == "TIM__":
            return "OK_SIGN", 0.88
        if pat == "TIMR_":
            return "FOUR_UP", 0.85
        if pat == "__MRP":
            return "ALIEN", 0.82
        if pat == "T_MRP":
            return "OK_SIGN", 0.88
        if pat == "_IM_P":
            return "WHATEVER", 0.85
        if pat == "TI_RP":
            return "SPIDER", 0.82

        if ext == 0:
            return "FIST", 0.8
        if ext == 1:
            return "ONE_FINGER", 0.75
        if ext == 2:
            return "TWO_FINGERS", 0.75
        if ext == 3:
            return "THREE_FINGERS", 0.75
        if ext == 4:
            return "FOUR_FINGERS", 0.75

        return None, 0.0

    def _get_distance(self, p1, p2):
        """Calculate 2D Euclidean distance between two landmark points."""
        return math.hypot(p1['x'] - p2['x'], p1['y'] - p2['y'])

    def _is_c_shape(self, hand):
        """Distinguish curved 'C' shape from an open palm using thumb-index gap ratio."""
        lm = hand.get('landmarks')
        if not lm or len(lm) <= 17:
            return False

        THUMB_TIP = 4
        INDEX_TIP = 8
        INDEX_MCP = 5
        PINKY_MCP = 17

        palm_width = self._get_distance(lm[INDEX_MCP], lm[PINKY_MCP])
        if palm_width == 0:
            return False

        ti_dist = self._get_distance(lm[THUMB_TIP], lm[INDEX_TIP])
        ratio = ti_dist / palm_width
        return 0.4 < ratio < 1.3

    def _disambiguate_ti(self, hand):
        """
        Resolve the TI___ collision between G (horizontal index) and L (vertical index).
        Returns (None, 0.0) when geometry cannot distinguish them cleanly.
        """
        lm = hand.get('landmarks')
        features = hand.get('features') or {}
        if lm and len(lm) > 8:
            base = lm[5]
            tip = lm[8]
            dx = tip['x'] - base['x']
            dy = tip['y'] - base['y']
        elif features.get('wrist') and features.get('fingertips', {}).get('index'):
            base_x, base_y = features['wrist']
            tip_x, tip_y = features['fingertips']['index']
            dx = tip_x - base_x
            dy = tip_y - base_y
        else:
            return None, 0.0

        if abs(dx) < 1e-4 and abs(dy) < 1e-4:
            return None, 0.0

        if dy < 0 and abs(dy) > abs(dx) * 1.25:
            return "L", 0.90
        if abs(dx) > abs(dy) * 1.25:
            return "G", 0.90
        return None, 0.0

    def _disambiguate_im(self, hand):
        """
        Resolve _IM__ into H (horizontal), V (vertical spread), or U (vertical close).
        Returns (None, 0.0) if orientation/landmarks are ambiguous.
        """
        lm = hand.get('landmarks')
        if not lm or len(lm) <= 12:
            return None, 0.0

        dx = lm[8]['x'] - lm[5]['x']
        dy = lm[8]['y'] - lm[5]['y']
        if abs(dx) < 1e-4 and abs(dy) < 1e-4:
            return None, 0.0

        if abs(dx) > abs(dy) * 1.25:
            return "H", 0.88
        if dy < 0 and abs(dy) > abs(dx) * 1.25:
            tip_dist = self._get_distance(lm[8], lm[12])
            palm_w = max(self._get_distance(lm[5], lm[17]), 1e-4)
            return ("V", 0.88) if (tip_dist / palm_w) >= 0.45 else ("U", 0.88)
        return None, 0.0

    def _recognize_alphabet(self, hand):
        """Single-hand fallback alphabet recognition without duplicate-key collisions."""
        if hand is None:
            return None, 0.0

        fingers = hand['features']['finger_states']
        pat = self._pattern(fingers)

        if pat in ("TIMRP", "TIMR_", "_IMRP") and self._is_c_shape(hand):
            return "C", 0.90

        if pat == "TI___":
            return self._disambiguate_ti(hand)

        if pat == "_IM__":
            return self._disambiguate_im(hand)

        PATTERNS = {
            "T____": "A",
            "_IMRP": "B",
            "_I___": "D",
            "_____": "E",
            "__MRP": "F",
            "____P": "I",
            "TIM__": "K",
            "_IMR_": "W",
            "T___P": "Y",
        }

        if pat in PATTERNS:
            return PATTERNS[pat], 0.90

        return None, 0.0

    def _recognize_number(self, hand, hand2=None):
        """Number recognition 0-10."""
        if hand is None:
            return None, 0.0

        fingers = hand['features']['finger_states']
        pat = self._pattern(fingers)

        PATTERNS = {
            "_____": "0",
            "_I___": "1",
            "_IM__": "2",
            "_IMR_": "3",
            "_IMRP": "4",
            "TIMRP": "5",
        }

        if pat in PATTERNS:
            return PATTERNS[pat], 0.95

        if hand2:
            ext1 = sum(fingers.values())
            ext2 = sum(hand2['features']['finger_states'].values())
            total = ext1 + ext2
            if 6 <= total <= 10:
                return str(total), 0.9

        return str(sum(fingers.values())), 0.75


# ========== GESTURE GUIDE ==========
GESTURE_GUIDE = {
    'ai_isl': {
        **{str(n): {
            'name': f'ISL Digit {n}', 'description': f'Pretrained ViT class "{n}" (1-9)', 'category': 'ISL Numbers (Pretrained ViT)', 'emoji': '🔢'
        } for n in range(1, 10)},
        **{letter: {
            'name': f'ISL Letter {letter}', 'description': f'Pretrained ViT class "{letter}" (A-Z, 1 or 2 hands)', 'category': 'ISL Alphabets (Pretrained ViT)', 'emoji': '🤟'
        } for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'},
    },
    'sentence': {
        'I_LOVE_YOU': {'name': 'I Love You', 'description': '🤟 Thumb + Index + Pinky', 'category': 'Love', 'emoji': '🤟'},
        'HOW_ARE_YOU': {'name': 'How Are You?', 'description': '🤙 Thumb + Pinky (Shaka)', 'category': 'Greeting', 'emoji': '🤙'},
        'ROCK': {'name': 'Rock On!', 'description': '🤘 Index + Pinky only', 'category': 'Fun', 'emoji': '🤘'},
        'GOOD': {'name': 'Good / Fine', 'description': '👍 Only Thumb up', 'category': 'Response', 'emoji': '👍'},
        'BAD': {'name': 'Bad / Thumbs Down', 'description': '👎 Only Thumb down', 'category': 'Response', 'emoji': '👎'},
        'I': {'name': 'I / Me', 'description': '👆 Index pointing to self (center)', 'category': 'Pronoun', 'emoji': '👆'},
        'YOU': {'name': 'You', 'description': '👉 Index pointing right', 'category': 'Pronoun', 'emoji': '👉'},
        'GO': {'name': 'Go', 'description': '👈 Index pointing left', 'category': 'Action', 'emoji': '👈'},
        'WHAT': {'name': 'What?', 'description': '☝️ Index up (questioning)', 'category': 'Question', 'emoji': '❓'},
        'PROMISE': {'name': 'Promise', 'description': '🤙 Only Pinky or crossed fingers', 'category': 'Trust', 'emoji': '🤞'},
        'NO': {'name': 'No / Peace', 'description': '✌️ Index + Middle', 'category': 'Response', 'emoji': '✌️'},
        'VICTORY': {'name': 'Victory', 'description': '✌️ Peace sign raised high', 'category': 'Success', 'emoji': '✌️'},
        'CALL': {'name': 'Call / Phone', 'description': '🤙 Thumb + Index (L shape high)', 'category': 'Action', 'emoji': '📞'},
        'WATER': {'name': 'Water', 'description': '💧 Index + Middle + Ring (high)', 'category': 'Needs', 'emoji': '💧'},
        'STOP': {'name': 'Stop', 'description': '✋ All 5 fingers, raised high', 'category': 'Action', 'emoji': '✋'},
        'HELLO': {'name': 'Hello / Hi', 'description': '👋 Open palm, mid-high position', 'category': 'Greeting', 'emoji': '👋'},
        'BYE': {'name': 'Goodbye', 'description': '👋 Open palm to the left side', 'category': 'Greeting', 'emoji': '👋'},
        'HI': {'name': 'Hi', 'description': '✋ Open palm, mid position', 'category': 'Greeting', 'emoji': '✋'},
        'PLEASE': {'name': 'Please', 'description': '🙏 Open palm, low position', 'category': 'Request', 'emoji': '🙏'},
        'THANK_YOU': {'name': 'Thank You', 'description': '🙏 Open palm near chin/center', 'category': 'Gratitude', 'emoji': '🙏'},
        'YES': {'name': 'Yes', 'description': '✊ Closed fist raised high', 'category': 'Response', 'emoji': '✊'},
        'SORRY': {'name': 'Sorry', 'description': '✊ Closed fist at chest center', 'category': 'Apology', 'emoji': '😔'},
        'PAIN': {'name': 'Pain / Hurt', 'description': '🤕 Both index fingers pointing', 'category': 'Needs', 'emoji': '🤕'},
        'SCHOOL': {'name': 'School', 'description': '🏫 Both open palms clapping together', 'category': 'Places', 'emoji': '🏫'},
        'OK_SIGN': {'name': 'OK / Perfect', 'description': '👌 Thumb + Index + Middle / T_MRP', 'category': 'Response', 'emoji': '👌'},
    },
    'alphabet': {letter: {
        'name': letter, 'description': f'Letter {letter} (AI ViT or single-hand fallback)', 'category': 'Alphabet', 'emoji': '🔤'
    } for letter in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'},
    'numbers': {str(n): {
        'name': str(n), 'description': f'{n} finger(s)', 'category': 'Numbers', 'emoji': '🔢'
    } for n in range(11)}
}
