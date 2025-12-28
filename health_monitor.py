"""
Advanced Health Monitoring System with "Stopwatch" Recovery
Tracks posture in 10-second cycles but uses accumulated time for recovery progress.
"""

import time
from datetime import datetime
from collections import defaultdict, deque
import json
import os

class PostureHealthMonitor:
    def __init__(self):
        # 10-second slot tracking
        self.slot_duration = 10.0
        self.current_slot_start = time.time()
        self.current_slot_frames = {'right': 0, 'wrong': 0, 'none': 0}
        self.slot_history = deque(maxlen=36)
        
        # 2-minute window
        self.window_2min_slots = 12
        self.wrong_slots_in_2min = 0
        
        # 5-minute recovery window parameters
        self.RECOVERY_DURATION = 300.0 # 5 Minutes in seconds
        self.recovery_accumulated_time = 0.0 # The "Stopwatch"
        self.last_update_time = time.time()
        
        # Legacy counters
        self.recovery_5min_slots = 30
        self.right_slots_in_recovery = 0
        self.recovery_start_time = None
        
        # State machine
        self.state = 'NORMAL'
        self.state_start_time = None
        
        # Alarm levels
        self.alarm_level = 0
        self.alarm_active = False
        
        # Time tracking
        self.current_posture = None
        self.posture_start_time = None
        
        # Session/Daily tracking
        self.session_start = datetime.now()
        self.session_data = []
        self.recovery_attempts = []
        self.failed_recoveries = 0
        self._initialize_daily_data()
        
        # Statistics
        self.stats = {
            'total_time': 0, 'correct_time': 0, 'wrong_time': 0,
            'alarms_triggered': 0, 'posture_changes': 0,
            'wrong_timer_resets': 0, 'slots_analyzed': 0,
            'wrong_slots': 0, 'right_slots': 0,
            'recovery_attempts': 0, 'failed_recoveries': 0,
        }
    
    def update_posture(self, posture_class, confidence):
        current_time = time.time()
        is_correct = posture_class and posture_class.startswith('R')
        is_wrong = posture_class and posture_class.startswith('W')
        
        # Calculate time passed since last frame update
        time_delta = current_time - self.last_update_time
        
        # --- FIXED RECOVERY LOGIC ---
        if self.state == 'RECOVERY_5MIN':
            # Increased tolerance to 3.0 seconds to handle Pi lag
            if is_correct and time_delta < 3.0:
                self.recovery_accumulated_time += time_delta
            
            # Check if Recovery is Complete
            if self.recovery_accumulated_time >= self.RECOVERY_DURATION:
                self.state = 'NORMAL'
                self.alarm_active = False
                self.alarm_level = 0
                self.stats['wrong_timer_resets'] += 1
                self.session_data.append({
                    'timestamp': datetime.now().isoformat(),
                    'action': 'recovery_success',
                    'accumulated_time': self.recovery_accumulated_time
                })
        
        self.last_update_time = current_time

        # Track current posture for stats
        if posture_class != self.current_posture:
            if self.current_posture and self.posture_start_time:
                elapsed = current_time - self.posture_start_time
                self.stats['total_time'] += elapsed
                if self.current_posture.startswith('R'): self.stats['correct_time'] += elapsed
                elif self.current_posture.startswith('W'): self.stats['wrong_time'] += elapsed
            
            self.current_posture = posture_class
            self.posture_start_time = current_time
            self.stats['posture_changes'] += 1
        
        # Count frame in current slot
        if is_correct: self.current_slot_frames['right'] += 1
        elif is_wrong: self.current_slot_frames['wrong'] += 1
        else: self.current_slot_frames['none'] += 1
        
        # Check if 10-second slot is complete
        elapsed_in_slot = current_time - self.current_slot_start
        if elapsed_in_slot >= self.slot_duration:
            total_frames = sum(self.current_slot_frames.values())
            if total_frames > 0:
                right_ratio = self.current_slot_frames['right'] / total_frames
                wrong_ratio = self.current_slot_frames['wrong'] / total_frames
                slot_type = 'wrong' if wrong_ratio > right_ratio else 'right'
                
                self.slot_history.append({
                    'type': slot_type, 'timestamp': current_time,
                    'right_frames': self.current_slot_frames['right'],
                    'wrong_frames': self.current_slot_frames['wrong'],
                    'total_frames': total_frames
                })
                
                self.stats['slots_analyzed'] += 1
                if slot_type == 'wrong': self.stats['wrong_slots'] += 1
                else: self.stats['right_slots'] += 1
                
                self._analyze_state()
            
            self.current_slot_start = current_time
            self.current_slot_frames = {'right': 0, 'wrong': 0, 'none': 0}
    
    def _analyze_state(self):
        if len(self.slot_history) < self.window_2min_slots: return
        
        recent_slots = list(self.slot_history)[-self.window_2min_slots:]
        wrong_count = sum(1 for s in recent_slots if s['type'] == 'wrong')
        right_count = sum(1 for s in recent_slots if s['type'] == 'right')
        self.wrong_slots_in_2min = wrong_count
        
        if self.state == 'NORMAL':
            if wrong_count > right_count:
                self.state = 'WARNING_2MIN'
                self.state_start_time = time.time()
                self.alarm_active = True
                self.alarm_level = 1
        
        elif self.state == 'WARNING_2MIN':
            if time.time() - self.state_start_time >= 120:
                if wrong_count > right_count:
                    # === ENTER RECOVERY MODE ===
                    self.state = 'RECOVERY_5MIN'
                    self.recovery_start_time = time.time()
                    self.recovery_accumulated_time = 0.0 
                    self.alarm_active = False
                    
                    # === ADD THIS MISSING LINE ===
                    self.stats['recovery_attempts'] += 1  # <--- Increments count immediately
                    # ==============================
                    
                else:
                    self.state = 'NORMAL'
                    self.alarm_active = False
                    self.alarm_level = 0
        
        elif self.state == 'RECOVERY_5MIN':
            if wrong_count > right_count:
                self.alarm_active = True
                self.alarm_level = 2
            else:
                self.alarm_active = False
                self.alarm_level = 0

    def get_current_posture_time(self):
        if not self.current_posture or not self.posture_start_time: return 0
        return time.time() - self.posture_start_time
    
    def get_slot_info(self):
        current_time = time.time()
        slot_elapsed = current_time - self.current_slot_start
        total_frames = sum(self.current_slot_frames.values())
        current_slot_type = 'none'
        if total_frames > 0:
            if self.current_slot_frames['wrong'] > self.current_slot_frames['right']:
                current_slot_type = 'wrong'
            else:
                current_slot_type = 'right'
        
        return {
            'elapsed': slot_elapsed,
            'remaining': max(0, self.slot_duration - slot_elapsed),
            'type': current_slot_type,
            'right_frames': self.current_slot_frames['right'],
            'wrong_frames': self.current_slot_frames['wrong'],
            'total_frames': total_frames
        }
    
    def check_alarms(self):
        current_time = time.time()
        slot_elapsed = current_time - self.current_slot_start
        slot_progress = slot_elapsed / self.slot_duration
        
        # Calculate red intensity based on state
        red_intensity = 0.0
        
        if self.state == 'WARNING_2MIN':
            red_intensity = 0.5 + (self.wrong_slots_in_2min / self.window_2min_slots) * 0.3
            
        elif self.state == 'RECOVERY_5MIN':
            if self.alarm_active:
                red_intensity = 0.9  # Intense Red (Slouching during recovery)
            else:
                red_intensity = 0.3  # Dim Red (Sitting correctly, but still locked)
                
        elif self.state == 'ALARM':
            red_intensity = 0.7
        
        buzzer_frequency = 0
        buzzer_duration = 0
        if self.alarm_active:
            if self.alarm_level == 1:
                buzzer_frequency = 600; buzzer_duration = 200
            elif self.alarm_level == 2:
                buzzer_frequency = 1000; buzzer_duration = 400
        
        # Calculate time left in the 2-minute warning window
        eval_timer = 0
        if self.state == 'WARNING_2MIN':
            elapsed = time.time() - self.state_start_time
            eval_timer = max(0, 120 - elapsed)

        recovery_progress = 0.0
        if self.state == 'RECOVERY_5MIN':
            recovery_progress = min(self.recovery_accumulated_time / self.RECOVERY_DURATION, 1.0)
        
        if self.alarm_active: self.stats['alarms_triggered'] += 1
        
        return {
            'active': self.alarm_active, 'level': self.alarm_level,
            'state': self.state, 'wrong_slots_2min': self.wrong_slots_in_2min,
            'red_intensity': red_intensity,
            'buzzer_frequency': buzzer_frequency, 'buzzer_duration': buzzer_duration,
            'recovery_progress': recovery_progress,
            'right_slots_recovery': self.right_slots_in_recovery,
            'slot_progress': slot_progress,
            'evaluation_timer': eval_timer
        }
    
    def get_positive_feedback(self):
        """Get positive feedback for correct posture."""
        if not self.current_posture or not self.current_posture.startswith('R'):
            return None
        
        correct_time = self.get_current_posture_time()
        correct_time_minutes = correct_time / 60.0
        
        rec_prog = 0.0
        if self.state == 'RECOVERY_5MIN':
            rec_prog = min(self.recovery_accumulated_time / self.RECOVERY_DURATION, 1.0)

        return {
            'time_minutes': correct_time_minutes,
            'state': self.state,
            'recovery_progress': rec_prog
        }
    
    def get_session_summary(self):
        """Get summary of current session, including the ongoing posture time."""
        
        # 1. Start with the "locked in" history
        current_total = self.stats['total_time']
        current_correct = self.stats['correct_time']
        current_wrong = self.stats['wrong_time']
        
        # 2. Add the time spent in the CURRENT posture (since the last switch)
        #    This fixes the "frozen timer" issue when sitting still.
        if self.current_posture and self.posture_start_time:
            elapsed = time.time() - self.posture_start_time
            current_total += elapsed
            
            if self.current_posture.startswith('R'):
                current_correct += elapsed
            elif self.current_posture.startswith('W'):
                current_wrong += elapsed
        
        # 3. Calculate Minutes
        total_minutes = current_total / 60.0
        correct_minutes = current_correct / 60.0
        wrong_minutes = current_wrong / 60.0
        
        if total_minutes > 0:
            correct_percent = (correct_minutes / total_minutes) * 100
        else:
            correct_percent = 0
        
        return {
            'session_duration_minutes': total_minutes,
            'correct_posture_percent': correct_percent,
            'correct_time_minutes': correct_minutes,
            'wrong_time_minutes': wrong_minutes,
            'alarms_triggered': self.stats['alarms_triggered'],
            'posture_changes': self.stats['posture_changes'],
            'wrong_timer_resets': self.stats['wrong_timer_resets']
        }
    
    def save_session(self, filename=None):
        """Save session data to JSON file and update daily data."""

        # === FIX 1: MARK ABORTED RECOVERY AS FAILED ===
        # If we are saving while the state is still RECOVERY, it means the user quit.
        if self.state == 'RECOVERY_5MIN':
            print("Session ended during Recovery -> Marking as Failed.")
            self.stats['failed_recoveries'] += 1
            # Reset state so we don't count it twice if save is called multiple times
            self.state = 'NORMAL' 
        # ==============================================

        if filename is None:
            filename = f"posture_session_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        
        summary = self.get_session_summary()
        data = {
            'session_start': self.session_start.isoformat(),
            'session_end': datetime.now().isoformat(),
            'summary': summary,
            'session_data': self.session_data,
            'recovery_attempts': self.recovery_attempts
        }
        
        with open(filename, 'w') as f:
            json.dump(data, f, indent=2)
        
        # Update daily data
        self._update_daily_data(summary)
        
        return filename
    
    def _initialize_daily_data(self):
        """Initialize daily data file if it doesn't exist."""
        today = datetime.now().strftime('%Y%m%d')
        daily_file = f"daily_data_{today}.json"
        
        if not os.path.exists(daily_file):
            daily_data = {
                'date': datetime.now().strftime('%Y-%m-%d'),
                'sessions': [],
                'total_time_minutes': 0,
                'total_correct_minutes': 0,
                'total_wrong_minutes': 0,
                'total_alarms': 0,
                'total_recovery_attempts': 0,
                'total_failed_recoveries': 0
            }
            with open(daily_file, 'w') as f:
                json.dump(daily_data, f, indent=2)
    
    def _update_daily_data(self, session_summary):
        """Update daily aggregated data."""
        today = datetime.now().strftime('%Y%m%d')
        daily_file = f"daily_data_{today}.json"
        
        # Load existing daily data
        if os.path.exists(daily_file):
            with open(daily_file, 'r') as f:
                daily_data = json.load(f)
        else:
            self._initialize_daily_data()
            with open(daily_file, 'r') as f:
                daily_data = json.load(f)
        
        # Add this session
        daily_data['sessions'].append({
            'start': self.session_start.isoformat(),
            'end': datetime.now().isoformat(),
            'summary': session_summary
        })
        
        # Update totals
        daily_data['total_time_minutes'] += session_summary.get('session_duration_minutes', 0)
        daily_data['total_correct_minutes'] += session_summary.get('correct_time_minutes', 0)
        daily_data['total_wrong_minutes'] += session_summary.get('wrong_time_minutes', 0)
        daily_data['total_alarms'] += session_summary.get('alarms_triggered', 0)
        daily_data['total_recovery_attempts'] += self.stats.get('recovery_attempts', 0)
        daily_data['total_failed_recoveries'] += self.stats.get('failed_recoveries', 0)
        
        # Save updated daily data
        with open(daily_file, 'w') as f:
            json.dump(daily_data, f, indent=2)
    
    def get_daily_report(self):
        """Get today's aggregated report including current session."""
        today = datetime.now().strftime('%Y%m%d')
        daily_file = f"daily_data_{today}.json"
        
        # Get current session summary
        current_summary = self.get_session_summary()
        
        # Load saved daily data
        if os.path.exists(daily_file):
            with open(daily_file, 'r') as f:
                daily_data = json.load(f)
        else:
            self._initialize_daily_data()
            with open(daily_file, 'r') as f:
                daily_data = json.load(f)
        
        # Calculate totals including current session
        total_time = daily_data.get('total_time_minutes', 0) + current_summary.get('session_duration_minutes', 0)
        total_correct = daily_data.get('total_correct_minutes', 0) + current_summary.get('correct_time_minutes', 0)
        total_wrong = daily_data.get('total_wrong_minutes', 0) + current_summary.get('wrong_time_minutes', 0)
        total_alarms = daily_data.get('total_alarms', 0) + current_summary.get('alarms_triggered', 0)
        total_recovery_attempts = daily_data.get('total_recovery_attempts', 0) + self.stats.get('recovery_attempts', 0)
        total_failed_recoveries = daily_data.get('total_failed_recoveries', 0) + self.stats.get('failed_recoveries', 0)
        
        if total_time > 0:
            correct_percent = (total_correct / total_time) * 100
        else:
            correct_percent = 0
        
        return {
            'date': daily_data.get('date', datetime.now().strftime('%Y-%m-%d')),
            'total_sessions': len(daily_data.get('sessions', [])) + 1,  # +1 for current session
            'total_time_minutes': total_time,
            'total_correct_minutes': total_correct,
            'total_wrong_minutes': total_wrong,
            'correct_percent': correct_percent,
            'total_alarms': total_alarms,
            'total_recovery_attempts': total_recovery_attempts,
            'total_failed_recoveries': total_failed_recoveries,
            'sessions': daily_data.get('sessions', []),
            'current_session': current_summary
        }
    
    def get_recovery_report(self):
        """Get detailed recovery report."""
        total_attempts = self.stats.get('recovery_attempts', 0)
        failed_attempts = self.stats.get('failed_recoveries', 0)
        
        if total_attempts > 0:
            success_rate = ((total_attempts - failed_attempts) / total_attempts) * 100
        else:
            success_rate = 100.0
        
        return {
            'total_attempts': total_attempts,
            'failed_attempts': failed_attempts,
            'successful_attempts': total_attempts - failed_attempts,
            'success_rate': success_rate,
            'current_state': self.state,
            'recovery_attempts': self.recovery_attempts,
            'right_slots_in_recovery': self.right_slots_in_recovery,
            'recovery_progress': self._get_recovery_progress()
        }
    
    def _get_recovery_progress(self):
        """Get current recovery progress if in recovery state."""
        if self.state == 'RECOVERY_5MIN':
            # UPDATED: Use accumulated time, NOT wall clock time
            progress = min(self.recovery_accumulated_time / self.RECOVERY_DURATION, 1.0)
            return {
                'elapsed_seconds': self.recovery_accumulated_time,
                'remaining_seconds': max(self.RECOVERY_DURATION - self.recovery_accumulated_time, 0),
                'progress_percent': progress * 100,
                'right_slots': self.right_slots_in_recovery, # legacy
                'required_slots': 20
            }
        return None
    
    def predict_diseases(self):
        """
        Predict diseases based on TOTAL DAILY wrong posture time and failed recoveries.
        """
        diseases = []
        
        # 1. Get Current Session Stats
        current_wrong_min = self.stats['wrong_time'] / 60.0
        current_failed = self.stats.get('failed_recoveries', 0)
        
        # 2. Get Saved Daily History
        saved_wrong_min = 0
        saved_failed = 0
        
        today = datetime.now().strftime('%Y%m%d')
        daily_file = f"daily_data_{today}.json"
        
        if os.path.exists(daily_file):
            try:
                with open(daily_file, 'r') as f:
                    data = json.load(f)
                    saved_wrong_min = data.get('total_wrong_minutes', 0)
                    saved_failed = data.get('total_failed_recoveries', 0)
            except:
                pass # If file read fails, just use current session data
        
        # 3. Calculate True Daily Totals
        total_wrong_minutes = saved_wrong_min + current_wrong_min
        total_failed_recoveries = saved_failed + current_failed
        
        # --- RULE SET (Based on Daily Accumulation) ---
        
        # Rule 1: Cumulative Time Stress
        if total_wrong_minutes >= 120:  # 2+ hours today
            diseases.append({
                'name': 'Chronic Neck Pain Risk',
                'risk': 'high',
                'reason': f'Daily wrong posture accumulated: {int(total_wrong_minutes)} mins (Critical)',
                'recommendation': 'Stop working immediately. Apply heat/ice.'
            })
        elif total_wrong_minutes >= 60:  # 1+ hour today
            diseases.append({
                'name': 'Forward Head Syndrome Risk',
                'risk': 'moderate',
                'reason': f'Daily wrong posture accumulated: {int(total_wrong_minutes)} mins',
                'recommendation': 'End session soon. Perform neck retractions.'
            })
        elif total_wrong_minutes >= 30:  # 30 mins today
            diseases.append({
                'name': 'Early Muscle Fatigue',
                'risk': 'low',
                'reason': f'Daily wrong posture passed 30 mins',
                'recommendation': 'Take a 5-minute walking break.'
            })
        
        # Rule 2: Fatigue / Inability to Recover
        if total_failed_recoveries >= 3:
            diseases.append({
                'name': 'Severe Postural Instability',
                'risk': 'high',
                'reason': f'Failed recovery {total_failed_recoveries} times today',
                'recommendation': 'Your core muscles are exhausted. Rest required.'
            })
        elif total_failed_recoveries >= 2:
            diseases.append({
                'name': 'Muscle Exhaustion',
                'risk': 'moderate',
                'reason': f'Failed recovery {total_failed_recoveries} times today',
                'recommendation': 'Do not force posture. Take a break.'
            })
        
        return diseases
    
    def reset_session(self):
        """Reset all tracking data for a new session."""
        self.current_posture = None
        self.posture_start_time = None
        self.current_slot_start = time.time()
        self.current_slot_frames = {'right': 0, 'wrong': 0, 'none': 0}
        self.slot_history.clear()
        self.wrong_slots_in_2min = 0
        self.right_slots_in_recovery = 0
        
        # RESET RECOVERY TRACKERS
        self.recovery_start_time = None
        self.recovery_accumulated_time = 0.0
        self.last_update_time = time.time()
        
        self.state = 'NORMAL'
        self.state_start_time = None
        self.alarm_level = 0
        self.alarm_active = False
        self.session_start = datetime.now()
        self.session_data = []
        self.stats = {
            'total_time': 0,
            'correct_time': 0,
            'wrong_time': 0,
            'alarms_triggered': 0,
            'posture_changes': 0,
            'wrong_timer_resets': 0,
            'slots_analyzed': 0,
            'wrong_slots': 0,
            'right_slots': 0,
            'recovery_attempts': 0,
            'failed_recoveries': 0,
        }
        
        # Initialize daily data
        self._initialize_daily_data()

    def apply_profile_settings(self, settings: dict):
        """
        Apply settings from a profile without resetting the session.
        This allows dynamic configuration changes without restart.

        Supported settings:
        - slot_duration: Time in seconds for each posture evaluation slot
        - recovery_duration: Total time required for recovery (seconds)
        - warning_window_slots: Number of slots for warning evaluation
        - alarm_enabled: Whether alarms are active
        - alarm_sensitivity: low/medium/high (affects thresholds)
        - target_posture_percent: Target percentage for correct posture
        """
        if not settings:
            return

        # Apply slot duration
        if 'slot_duration' in settings:
            self.slot_duration = float(settings['slot_duration'])
            print(f"[Profile] Slot duration set to {self.slot_duration}s")

        # Apply recovery duration
        if 'recovery_duration' in settings:
            self.RECOVERY_DURATION = float(settings['recovery_duration'])
            print(f"[Profile] Recovery duration set to {self.RECOVERY_DURATION}s")

        # Apply warning window slots
        if 'warning_window_slots' in settings:
            self.window_2min_slots = int(settings['warning_window_slots'])
            print(f"[Profile] Warning window slots set to {self.window_2min_slots}")

        # Apply alarm sensitivity (adjusts thresholds)
        if 'alarm_sensitivity' in settings:
            sensitivity = settings['alarm_sensitivity']
            if sensitivity == 'low':
                # More tolerant - requires more wrong slots to trigger
                self.window_2min_slots = 15
            elif sensitivity == 'high':
                # Less tolerant - triggers faster
                self.window_2min_slots = 9
            else:  # medium (default)
                self.window_2min_slots = 12
            print(f"[Profile] Alarm sensitivity set to {sensitivity}")

        # Store additional settings for reference
        self._profile_settings = settings
        print(f"[Profile] Settings applied successfully")

    def get_applied_settings(self) -> dict:
        """Get the currently applied profile settings."""
        return getattr(self, '_profile_settings', {})