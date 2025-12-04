"""
Advanced Health Monitoring System with 10-second Slot Analysis
Tracks posture in 10-second cycles and implements 2-minute/5-minute recovery system.
"""

import time
from datetime import datetime
from collections import defaultdict, deque
import json
import os


class PostureHealthMonitor:
    """
    Advanced monitor using 10-second slot analysis with 2-minute/5-minute recovery system.
    """
    
    def __init__(self):
        # 10-second slot tracking
        self.slot_duration = 10.0  # 10 seconds per slot
        self.current_slot_start = time.time()
        self.current_slot_frames = {'right': 0, 'wrong': 0, 'none': 0}
        self.slot_history = deque(maxlen=36)  # Store last 36 slots (6 minutes max)
        
        # 2-minute window (12 slots of 10 seconds each)
        self.window_2min_slots = 12
        self.wrong_slots_in_2min = 0
        
        # 5-minute recovery window (30 slots)
        self.recovery_5min_slots = 30
        self.right_slots_in_recovery = 0
        self.recovery_start_time = None
        
        # State machine
        self.state = 'NORMAL'  # NORMAL, WARNING_2MIN, RECOVERY_5MIN, ALARM
        self.state_start_time = None
        
        # Alarm levels
        self.alarm_level = 0  # 0 = none, 1 = soft, 2 = hard
        self.alarm_active = False
        
        # Time tracking (for display)
        self.current_posture = None
        self.posture_start_time = None
        
        # Session tracking
        self.session_start = datetime.now()
        self.session_data = []
        
        # Daily tracking
        self.daily_data_file = f"daily_data_{datetime.now().strftime('%Y%m%d')}.json"
        self.recovery_attempts = []  # Track recovery attempts
        self.failed_recoveries = 0  # Count failed recovery attempts
        
        # Initialize daily data if needed
        self._initialize_daily_data()
        
        # Statistics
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
    
    def update_posture(self, posture_class, confidence):
        """
        Update posture and analyze in 10-second slots.
        
        Args:
            posture_class: Detected posture class (R1-R10, W1-W10, or None)
            confidence: Confidence score (0-1)
        """
        current_time = time.time()
        is_correct = posture_class and posture_class.startswith('R')
        is_wrong = posture_class and posture_class.startswith('W')
        
        # Track current posture for display and stats
        if posture_class != self.current_posture:
            # Update stats for previous posture
            if self.current_posture and self.posture_start_time:
                elapsed = current_time - self.posture_start_time
                self.stats['total_time'] += elapsed
                if self.current_posture.startswith('R'):
                    self.stats['correct_time'] += elapsed
                elif self.current_posture.startswith('W'):
                    self.stats['wrong_time'] += elapsed
            
            self.current_posture = posture_class
            self.posture_start_time = current_time
            self.stats['posture_changes'] += 1
        
        # Count frame in current slot
        if is_correct:
            self.current_slot_frames['right'] += 1
        elif is_wrong:
            self.current_slot_frames['wrong'] += 1
        else:
            self.current_slot_frames['none'] += 1
        
        # Check if 10-second slot is complete
        elapsed_in_slot = current_time - self.current_slot_start
        if elapsed_in_slot >= self.slot_duration:
            # Classify slot based on majority
            total_frames = sum(self.current_slot_frames.values())
            if total_frames > 0:
                right_ratio = self.current_slot_frames['right'] / total_frames
                wrong_ratio = self.current_slot_frames['wrong'] / total_frames
                
                # Classify slot: if wrong frames > right frames, it's a wrong slot
                slot_type = 'wrong' if wrong_ratio > right_ratio else 'right'
                
                # Store slot
                self.slot_history.append({
                    'type': slot_type,
                    'timestamp': current_time,
                    'right_frames': self.current_slot_frames['right'],
                    'wrong_frames': self.current_slot_frames['wrong'],
                    'total_frames': total_frames
                })
                
                self.stats['slots_analyzed'] += 1
                if slot_type == 'wrong':
                    self.stats['wrong_slots'] += 1
                else:
                    self.stats['right_slots'] += 1
                
                # Analyze state based on slot history
                self._analyze_state()
            
            # Reset for next slot
            self.current_slot_start = current_time
            self.current_slot_frames = {'right': 0, 'wrong': 0, 'none': 0}
    
    def _analyze_state(self):
        """Analyze current state based on slot history."""
        if len(self.slot_history) < self.window_2min_slots:
            # Not enough data yet
            self.state = 'NORMAL'
            self.alarm_active = False
            self.alarm_level = 0
            return
        
        # Get last 12 slots (2 minutes)
        recent_slots = list(self.slot_history)[-self.window_2min_slots:]
        wrong_count = sum(1 for s in recent_slots if s['type'] == 'wrong')
        right_count = sum(1 for s in recent_slots if s['type'] == 'right')
        
        self.wrong_slots_in_2min = wrong_count
        
        # State machine logic
        if self.state == 'NORMAL':
            # Check if 2 minutes of mostly wrong slots
            if wrong_count > right_count:  # Majority wrong
                self.state = 'WARNING_2MIN'
                self.state_start_time = time.time()
                self.alarm_active = True
                self.alarm_level = 1  # Soft alarm
                self.session_data.append({
                    'timestamp': datetime.now().isoformat(),
                    'action': 'state_change',
                    'new_state': 'WARNING_2MIN',
                    'wrong_slots': wrong_count
                })
        
        elif self.state == 'WARNING_2MIN':
            # After 2 minutes of warning, enter recovery period
            if time.time() - self.state_start_time >= 120:  # 2 minutes passed
                if wrong_count > right_count:
                    # Still mostly wrong, enter recovery period
                    self.state = 'RECOVERY_5MIN'
                    self.recovery_start_time = time.time()
                    self.right_slots_in_recovery = 0
                    self.alarm_active = False  # Pause alarm during recovery
                    self.session_data.append({
                        'timestamp': datetime.now().isoformat(),
                        'action': 'state_change',
                        'new_state': 'RECOVERY_5MIN'
                    })
                else:
                    # Recovered, back to normal
                    self.state = 'NORMAL'
                    self.alarm_active = False
                    self.alarm_level = 0
        
        elif self.state == 'RECOVERY_5MIN':
            # Count right slots in recovery
            recovery_slots = list(self.slot_history)[-self.recovery_5min_slots:]
            self.right_slots_in_recovery = sum(1 for s in recovery_slots if s['type'] == 'right')
            
            # Check if user gets wrong during recovery (buzz HARD)
            if wrong_count > right_count:
                self.alarm_active = True
                self.alarm_level = 2  # HARD alarm
                self.session_data.append({
                    'timestamp': datetime.now().isoformat(),
                    'action': 'hard_alarm_during_recovery',
                    'wrong_slots': wrong_count
                })
            else:
                self.alarm_active = False
            
            # Check if 5 minutes passed
            if time.time() - self.recovery_start_time >= 300:  # 5 minutes
                if self.right_slots_in_recovery > (self.recovery_5min_slots // 2):
                    # Successfully recovered (majority right slots)
                    self.state = 'NORMAL'
                    self.alarm_active = False
                    self.alarm_level = 0
                    self.stats['wrong_timer_resets'] += 1
                    self.session_data.append({
                        'timestamp': datetime.now().isoformat(),
                        'action': 'recovery_success',
                        'right_slots': self.right_slots_in_recovery
                    })
                else:
                    # Failed recovery, but continue monitoring
                    self.state = 'ALARM'
                    self.state_start_time = time.time()
        
        elif self.state == 'ALARM':
            # After recovery period, if user gets 2 minutes wrong again
            if wrong_count > right_count:
                # Check if continuous 2 minutes of wrong
                if time.time() - self.state_start_time >= 120:
                    self.alarm_active = True
                    self.alarm_level = 1  # Soft alarm
                else:
                    self.alarm_active = False
            else:
                # Recovered
                self.state = 'NORMAL'
                self.alarm_active = False
                self.alarm_level = 0
    
    def get_current_posture_time(self):
        """Get time spent in current posture (in seconds)."""
        if not self.current_posture or not self.posture_start_time:
            return 0
        return time.time() - self.posture_start_time
    
    def get_slot_info(self):
        """Get information about current 10-second slot."""
        current_time = time.time()
        slot_elapsed = current_time - self.current_slot_start
        slot_remaining = max(0, self.slot_duration - slot_elapsed)
        
        total_frames = sum(self.current_slot_frames.values())
        if total_frames > 0:
            right_ratio = self.current_slot_frames['right'] / total_frames
            wrong_ratio = self.current_slot_frames['wrong'] / total_frames
            current_slot_type = 'wrong' if wrong_ratio > right_ratio else 'right'
        else:
            current_slot_type = 'none'
        
        return {
            'elapsed': slot_elapsed,
            'remaining': slot_remaining,
            'type': current_slot_type,
            'right_frames': self.current_slot_frames['right'],
            'wrong_frames': self.current_slot_frames['wrong'],
            'total_frames': total_frames
        }
    
    def check_alarms(self):
        """
        Check if alarms should be triggered based on slot analysis.
        
        Returns:
            dict with alarm info: {
                'active': bool,
                'level': 0-2 (0=none, 1=soft, 2=hard),
                'state': str,
                'wrong_slots_2min': int,
                'red_intensity': float (0.0-1.0),
                'buzzer_frequency': int (Hz),
                'buzzer_duration': int (ms),
                'recovery_progress': float (0.0-1.0)
            }
        """
        # Get current slot progress
        current_time = time.time()
        slot_elapsed = current_time - self.current_slot_start
        slot_progress = slot_elapsed / self.slot_duration
        
        # Calculate red intensity based on state and wrong slots
        red_intensity = 0.0
        if self.state == 'WARNING_2MIN':
            red_intensity = 0.5 + (self.wrong_slots_in_2min / self.window_2min_slots) * 0.3
        elif self.state == 'RECOVERY_5MIN' and self.alarm_active:
            red_intensity = 0.9  # Hard alarm during recovery
        elif self.state == 'ALARM':
            red_intensity = 0.7  # Soft alarm after recovery
        
        # Calculate buzzer parameters
        buzzer_frequency = 0
        buzzer_duration = 0
        if self.alarm_active:
            if self.alarm_level == 1:  # Soft alarm
                buzzer_frequency = 600
                buzzer_duration = 200
            elif self.alarm_level == 2:  # Hard alarm
                buzzer_frequency = 1000
                buzzer_duration = 400
        
        # Calculate recovery progress
        recovery_progress = 0.0
        if self.state == 'RECOVERY_5MIN' and self.recovery_start_time:
            elapsed = current_time - self.recovery_start_time
            recovery_progress = min(elapsed / 300.0, 1.0)  # 5 minutes = 300 seconds
            recovery_progress = max(0.0, min(1.0, recovery_progress))
        
        if self.alarm_active:
            self.stats['alarms_triggered'] += 1
        
        return {
            'active': self.alarm_active,
            'level': self.alarm_level,
            'state': self.state,
            'wrong_slots_2min': self.wrong_slots_in_2min,
            'red_intensity': red_intensity,
            'buzzer_frequency': buzzer_frequency,
            'buzzer_duration': buzzer_duration,
            'recovery_progress': recovery_progress,
            'right_slots_recovery': self.right_slots_in_recovery,
            'slot_progress': slot_progress
        }
    
    def get_positive_feedback(self):
        """Get positive feedback for correct posture."""
        if not self.current_posture or not self.current_posture.startswith('R'):
            return None
        
        correct_time = self.get_current_posture_time()
        correct_time_minutes = correct_time / 60.0
        
        return {
            'time_minutes': correct_time_minutes,
            'state': self.state,
            'recovery_progress': self.right_slots_in_recovery / self.recovery_5min_slots if self.state == 'RECOVERY_5MIN' else 0.0
        }
    
    def get_session_summary(self):
        """Get summary of current session."""
        total_minutes = self.stats['total_time'] / 60.0
        correct_minutes = self.stats['correct_time'] / 60.0
        wrong_minutes = self.stats['wrong_time'] / 60.0
        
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
            success_rate = 100.0  # No attempts = 100% success rate
        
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
        if self.state == 'RECOVERY_5MIN' and self.recovery_start_time:
            elapsed = time.time() - self.recovery_start_time
            progress = min(elapsed / 300.0, 1.0)  # 5 minutes = 300 seconds
            return {
                'elapsed_seconds': elapsed,
                'remaining_seconds': max(300 - elapsed, 0),
                'progress_percent': progress * 100,
                'right_slots': self.right_slots_in_recovery,
                'required_slots': 20
            }
        return None
    
    def predict_diseases(self):
        """
        Predict diseases based on wrong posture time and failed recoveries.
        Returns list of predicted diseases with risk levels.
        """
        diseases = []
        wrong_minutes = self.stats['wrong_time'] / 60.0
        failed_recoveries = self.stats.get('failed_recoveries', 0)
        
        # Disease prediction based on wrong posture time
        if wrong_minutes >= 120:  # 2+ hours
            diseases.append({
                'name': 'Chronic Neck Pain',
                'risk': 'high',
                'reason': f'Extended wrong posture time: {wrong_minutes:.1f} minutes',
                'recommendation': 'Consult a healthcare professional immediately'
            })
        elif wrong_minutes >= 60:  # 1+ hour
            diseases.append({
                'name': 'Forward Head Posture Syndrome',
                'risk': 'high',
                'reason': f'Prolonged wrong posture: {wrong_minutes:.1f} minutes',
                'recommendation': 'Take frequent breaks and correct posture'
            })
        elif wrong_minutes >= 30:
            diseases.append({
                'name': 'Cervical Strain',
                'risk': 'moderate',
                'reason': f'Wrong posture maintained for {wrong_minutes:.1f} minutes',
                'recommendation': 'Improve posture and take breaks'
            })
        
        # Disease prediction based on failed recoveries
        if failed_recoveries >= 3:
            diseases.append({
                'name': 'Postural Instability',
                'risk': 'high',
                'reason': f'Multiple failed recovery attempts: {failed_recoveries}',
                'recommendation': 'Consider ergonomic assessment and physical therapy'
            })
        elif failed_recoveries >= 2:
            diseases.append({
                'name': 'Muscle Fatigue',
                'risk': 'moderate',
                'reason': f'Recovery attempts failed: {failed_recoveries}',
                'recommendation': 'Focus on maintaining correct posture consistently'
            })
        
        # Check if currently in failed recovery state
        if self.state == 'ALARM' and self.recovery_start_time:
            elapsed = time.time() - self.recovery_start_time
            if elapsed > 300:  # Recovery period passed but still in alarm
                diseases.append({
                    'name': 'Persistent Postural Dysfunction',
                    'risk': 'high',
                    'reason': 'Unable to maintain correct posture after recovery period',
                    'recommendation': 'Seek professional ergonomic consultation'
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
        self.recovery_start_time = None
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

