//! Sorted non-overlapping interval calendar with gap insertion per device lane.

use crate::domain::{SchedulerError, TaskId};

/// Reserved execution interval `[start_us, finish_us)` for a single task.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Interval {
    pub start_us: u64,
    pub finish_us: u64,
    pub task_id: TaskId,
}

/// Exclusive single-device timeline supporting earliest-gap insertion.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceCalendar {
    available_us: u64,
    intervals: Vec<Interval>,
}

impl DeviceCalendar {
    /// Creates an empty calendar available starting at `available_us`.
    pub fn new(available_us: u64) -> Self {
        Self {
            available_us,
            intervals: Vec::new(),
        }
    }

    pub fn available_us(&self) -> u64 {
        self.available_us
    }

    pub fn intervals(&self) -> &[Interval] {
        &self.intervals
    }

    pub fn makespan_us(&self) -> u64 {
        self.intervals.last().map_or(0, |iv| iv.finish_us)
    }

    /// Finds the earliest start time `>= max(ready_us, available_us)` that fits `duration_us`.
    pub fn earliest_slot(&self, ready_us: u64, duration_us: u64) -> Result<u64, SchedulerError> {
        if duration_us == 0 {
            return Err(SchedulerError::InvalidInput(
                "interval duration must be > 0".to_string(),
            ));
        }
        let mut cursor = ready_us.max(self.available_us);
        for iv in &self.intervals {
            if iv.finish_us <= cursor {
                continue;
            }
            let end = cursor.checked_add(duration_us).ok_or_else(|| {
                SchedulerError::InvalidInput("arithmetic overflow finding device slot".to_string())
            })?;
            if end <= iv.start_us {
                return Ok(cursor);
            }
            cursor = iv.finish_us;
        }
        cursor.checked_add(duration_us).ok_or_else(|| {
            SchedulerError::InvalidInput("arithmetic overflow finding trailing slot".to_string())
        })?;
        Ok(cursor)
    }

    /// Inserts `[start_us, finish_us)` in sorted order after checking non-overlap.
    pub fn insert(
        &mut self,
        start_us: u64,
        finish_us: u64,
        task_id: TaskId,
    ) -> Result<(), SchedulerError> {
        if finish_us <= start_us {
            return Err(SchedulerError::InvalidInput(format!(
                "task '{task_id}' has non-positive interval [{start_us}, {finish_us})"
            )));
        }
        if start_us < self.available_us {
            return Err(SchedulerError::InvalidInput(format!(
                "task '{task_id}' starts at {start_us} before availability {}",
                self.available_us
            )));
        }
        let pos = self.intervals.partition_point(|iv| {
            iv.start_us < start_us || (iv.start_us == start_us && iv.finish_us < finish_us)
        });
        if pos > 0 && self.intervals[pos - 1].finish_us > start_us {
            return Err(SchedulerError::Internal(format!(
                "interval overlap inserting '{task_id}' [{start_us}, {finish_us}) after '{}'",
                self.intervals[pos - 1].task_id
            )));
        }
        if pos < self.intervals.len() && finish_us > self.intervals[pos].start_us {
            return Err(SchedulerError::Internal(format!(
                "interval overlap inserting '{task_id}' [{start_us}, {finish_us}) before '{}'",
                self.intervals[pos].task_id
            )));
        }
        self.intervals.insert(
            pos,
            Interval {
                start_us,
                finish_us,
                task_id,
            },
        );
        Ok(())
    }
}
