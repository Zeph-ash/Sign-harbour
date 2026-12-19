"""
Sentence Formation Module
Combines confirmed recognized gestures into natural sentences using deterministic
hold and pause thresholds.
"""

import time
import config


class SentenceFormer:
    """
    Forms sentences from a timed buffer of recognized gestures.

    Behavior:
    - A sign must be held continuously for >= gesture_hold_time to confirm.
    - Holding the same sign continuously does not duplicate it.
    - Losing tracking or releasing for >= pause_threshold resets the active hold
      so an intentional second repetition of the same sign can be recorded.
    - Timeout checks run independently of hand detection and finalize at most once.
    """

    def __init__(
        self,
        time_fn=None,
        buffer_duration=None,
        gesture_hold_time=None,
        pause_threshold=None,
        min_confidence=None,
    ):
        self._time = time_fn or time.time
        self.buffer_duration = config.GESTURE_BUFFER_DURATION if buffer_duration is None else float(buffer_duration)
        self.gesture_hold_time = config.GESTURE_HOLD_TIME if gesture_hold_time is None else float(gesture_hold_time)
        self.pause_threshold = config.PAUSE_THRESHOLD if pause_threshold is None else float(pause_threshold)
        self.min_confidence = config.HF_CONFIDENCE_THRESHOLD if min_confidence is None else float(min_confidence)

        self.is_recording = False
        self.recording_start_time = None
        self.last_completed_sentence = ""

        # Hold / release tracking
        self.candidate_gesture = None
        self.candidate_start_time = None
        self.current_hold_confirmed = False
        self.no_gesture_since = None

        # Confirmed gestures in chronological order
        self.confirmed_gestures = []

        # Multi-token phrase grammar rules (longest keys checked first)
        self.grammar_rules = {
            ('HOW', 'ARE', 'YOU'): 'How are you?',
            ('I', 'AM', 'FINE'): 'I am fine',
            ('I', 'AM'): 'I am',
            ('I', 'NEED'): 'I need',
            ('THANK', 'YOU'): 'Thank you',
            ('COME', 'HERE'): 'Come here',
        }

        # Word mappings for gesture tokens
        self.word_map = {
            'I_LOVE_YOU': 'I love you',
            'HOW_ARE_YOU': 'How are you?',
            'ROCK': 'Rock on!',
            'GOOD': 'Good',
            'BAD': 'Bad',
            'I': 'I',
            'YOU': 'You',
            'GO': 'Go',
            'WHAT': 'What?',
            'PROMISE': 'I promise',
            'NO': 'No',
            'VICTORY': 'Victory!',
            'CALL': 'Call me',
            'WATER': 'Water',
            'THREE': 'Three',
            'STOP': 'Stop',
            'HELLO': 'Hello',
            'BYE': 'Goodbye',
            'PLEASE': 'Please',
            'HI': 'Hi',
            'THANK_YOU': 'Thank you',
            'WAIT': 'Wait',
            'FOUR': 'Four',
            'YES': 'Yes',
            'SORRY': 'Sorry',
            'FIST': 'Yes',
            'HELP': 'Help!',
            'PAIN': 'I am in pain',
            'EMERGENCY': 'Emergency!',
            'SCHOOL': 'School',
            'OK_SIGN': 'OK',
            'OKAY': 'Okay',
            'I_AM_FINE': 'I am fine',
            'COME_HERE': 'Come here',
            'NAME': 'My name is',
            'WASHROOM': 'I need the washroom',
        }

    def _reset_hold_state(self):
        self.candidate_gesture = None
        self.candidate_start_time = None
        self.current_hold_confirmed = False
        self.no_gesture_since = None

    def start_recording(self):
        """Start a new timed recording session."""
        self.is_recording = True
        self.recording_start_time = self._time()
        self.last_completed_sentence = ""
        self.confirmed_gestures = []
        self._reset_hold_state()

    def stop_recording(self):
        """Idempotently stop recording and return the formed sentence."""
        if not self.is_recording:
            return self.last_completed_sentence
        self.is_recording = False
        self._reset_hold_state()
        sentence = self.form_sentence()
        self.last_completed_sentence = sentence
        return sentence

    def check_timeout(self):
        """
        Check whether the active recording buffer has reached buffer_duration.
        Safe to call regardless of whether hands/gestures are currently visible.
        Finalizes at most once.
        """
        if not self.is_recording or self.recording_start_time is None:
            return None

        elapsed = max(0.0, self._time() - self.recording_start_time)
        if elapsed >= self.buffer_duration:
            sentence = self.stop_recording()
            return {
                'is_recording': False,
                'gestures': self.confirmed_gestures.copy(),
                'sentence': sentence,
                'elapsed_time': elapsed,
                'completed': True,
            }
        return None

    def notify_no_gesture(self):
        """
        Notify the sentence former that tracking was lost or no confident gesture
        is present. After pause_threshold seconds, the active hold resets so a
        repeated gesture can be recorded intentionally.
        """
        if not self.is_recording:
            return {
                'is_recording': False,
                'gestures': [],
                'elapsed_time': 0.0,
                'completed': False,
            }

        timeout_result = self.check_timeout()
        if timeout_result:
            return timeout_result

        now = self._time()
        if self.no_gesture_since is None:
            self.no_gesture_since = now

        if (now - self.no_gesture_since) >= self.pause_threshold:
            self.candidate_gesture = None
            self.candidate_start_time = None
            self.current_hold_confirmed = False

        elapsed = max(0.0, now - self.recording_start_time)
        return {
            'is_recording': True,
            'gestures': self.confirmed_gestures.copy(),
            'elapsed_time': elapsed,
            'current_gesture': None,
            'completed': False,
        }

    def add_gesture(self, gesture, confidence, mode='sentence'):
        """
        Process a frame's recognized gesture during recording.

        If gesture is None or confidence <= 0.5, treats the frame as a release/pause step.
        """
        if not self.is_recording:
            return {
                'is_recording': False,
                'gestures': [],
                'elapsed_time': 0.0,
                'completed': False,
            }

        timeout_result = self.check_timeout()
        if timeout_result:
            return timeout_result

        if not gesture or confidence < self.min_confidence:
            return self.notify_no_gesture()

        now = self._time()
        self.no_gesture_since = None

        if gesture == self.candidate_gesture:
            if not self.current_hold_confirmed:
                hold_duration = now - self.candidate_start_time
                if hold_duration >= self.gesture_hold_time:
                    self.confirmed_gestures.append(gesture)
                    self.current_hold_confirmed = True
        else:
            # Transitioned directly to a different gesture without a pause
            self.candidate_gesture = gesture
            self.candidate_start_time = now
            self.current_hold_confirmed = False
            if self.gesture_hold_time <= 0.0:
                self.confirmed_gestures.append(gesture)
                self.current_hold_confirmed = True

        elapsed = max(0.0, now - self.recording_start_time)
        return {
            'is_recording': True,
            'gestures': self.confirmed_gestures.copy(),
            'elapsed_time': elapsed,
            'current_gesture': gesture,
            'completed': False,
        }

    def form_sentence(self):
        """Form a formatted sentence from confirmed gestures using grammar_rules and word_map."""
        if not self.confirmed_gestures:
            return ""

        gestures = list(self.confirmed_gestures)
        sorted_rules = sorted(self.grammar_rules.items(), key=lambda kv: -len(kv[0]))

        words = []
        spelling_buffer = []
        i = 0

        def _flush_spelling():
            if spelling_buffer:
                spelled = ''.join(spelling_buffer)
                words.append(spelled.capitalize())
                spelling_buffer.clear()

        while i < len(gestures):
            matched_rule = None
            for seq, phrase in sorted_rules:
                n = len(seq)
                if tuple(gestures[i:i + n]) == seq:
                    matched_rule = (n, phrase)
                    break

            if matched_rule:
                _flush_spelling()
                n, phrase = matched_rule
                words.append(phrase)
                i += n
                continue

            g = gestures[i]
            if len(g) == 1 and g.isalpha():
                spelling_buffer.append(g)
            else:
                _flush_spelling()
                if g in self.word_map:
                    words.append(self.word_map[g])
                else:
                    words.append(g.replace('_', ' ').title())
            i += 1

        _flush_spelling()
        if not words:
            return ""

        return self._apply_grammar(words)

    def undo_last(self):
        """Remove the last confirmed gesture and refresh the formed sentence if stopped."""
        if not self.confirmed_gestures:
            return None
        removed = self.confirmed_gestures.pop()
        if not self.is_recording:
            self.last_completed_sentence = self.form_sentence() if self.confirmed_gestures else ""
        return removed

    def _apply_grammar(self, words):
        """Normalize spacing, capitalization, and end punctuation while preserving intentional repeats."""
        tokens = [token.strip() for token in words if token and token.strip()]
        if not tokens:
            return ""

        sentence = ' '.join(tokens)
        sentence = sentence[0].upper() + sentence[1:]

        if sentence[-1] not in '.!?':
            first_word = tokens[0].lower().rstrip('.!?')
            if first_word in {'how', 'what', 'where', 'when', 'why', 'who'} or any(
                t.endswith('?') for t in tokens
            ):
                if not sentence.endswith('?'):
                    sentence += '?'
            else:
                sentence += '.'

        return sentence.strip()

    def get_recording_progress(self):
        """Get current recording progress, checking for timeout automatically."""
        self.check_timeout()
        if not self.is_recording or self.recording_start_time is None:
            return {
                'is_recording': False,
                'progress': 0.0,
                'elapsed': 0.0,
                'remaining': self.buffer_duration,
                'gesture_count': len(self.confirmed_gestures),
            }

        elapsed = max(0.0, self._time() - self.recording_start_time)
        progress = min(elapsed / self.buffer_duration, 1.0) if self.buffer_duration > 0 else 1.0

        return {
            'is_recording': True,
            'progress': progress,
            'elapsed': elapsed,
            'remaining': max(0.0, self.buffer_duration - elapsed),
            'gesture_count': len(self.confirmed_gestures),
        }

    def clear(self):
        """Clear all buffers and recording state."""
        self.confirmed_gestures = []
        self.last_completed_sentence = ""
        self.is_recording = False
        self.recording_start_time = None
        self._reset_hold_state()
