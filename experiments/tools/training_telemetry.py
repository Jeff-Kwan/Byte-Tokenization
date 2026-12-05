"""CPU-only training counters and buffered, sparse ceiling events."""
import bisect
import json
from collections import Counter
from itertools import accumulate


def _length_summary(histogram):
    ordered=sorted(histogram)
    cumulative=list(accumulate(histogram[n] for n in ordered));count=cumulative[-1]
    median=sum(ordered[bisect.bisect_right(cumulative,rank)] for rank in ((count-1)//2,count//2))/2
    return dict(count=count,min=ordered[0],mean=sum(n*k for n,k in histogram.items())/count,
                median=median,max=ordered[-1])


class TrainingTelemetry:
    def __init__(self, path, *, model_name, book_offsets=(), levels=1, ceiling_mode="skip"):
        self.path=path;self.model_name=model_name;self.books=book_offsets;self.levels=levels
        self.ceiling_mode=ceiling_mode;self.capped=0;self.removed=0
        self.step=0;self.context=[];self.submitted=0;self.level_observations=Counter();self.examined=0;self.skipped=0;self.batches=0
        self.level_triggers=Counter({i:0 for i in range(levels)});self.actual=Counter();self.padded=Counter()
        self._seen=set();self._affected=set();self._last_skip_step=None;self._sources=set();self.pending=[]
        self.sampled_lengths={}

    def begin(self, step, context):
        if step!=self.step:self._seen.clear();self._affected.clear()
        self.step=step;self.context=context;self.submitted+=len(context)

    def observe(self, level, counts, eligible, executed, rejected, ceiling):
        """All arguments are Python values read through existing route metadata."""
        self.level_observations[level]+=len(counts)
        if counts:self.sampled_lengths.setdefault(level,Counter()).update(n for row in counts for n in row)
        for row,(a,e,used,blocked) in enumerate(zip(counts,eligible,executed,rejected)):
            identity=self.context[row];key=(self.step,identity['batch_row'])
            if key not in self._seen:self.examined+=1;self._seen.add(key)
            if not (self.levels>1 and level==0):
                self.actual[f'selected_level{level}']+=used[0]
                self.actual[f'reward_level{level}']+=sum(used[1:])
            clipped = self.ceiling_mode == 'truncate' and a != used
            if not blocked and not clipped:continue
            self.level_triggers[level]+=1
            if clipped:self.removed+=sum(a)-sum(used)
            if key in self._affected:continue
            self._affected.add(key)
            start=identity['source_byte_offset']
            if blocked:
                self.skipped+=1;self._sources.add(start)
                if self._last_skip_step!=self.step:self.batches+=1;self._last_skip_step=self.step
            else:
                self.capped+=1
            book=bisect.bisect_right(self.books,start)-1 if len(self.books) else None
            self.pending.append(dict(model=self.model_name,step=self.step,**identity,
                action='skip' if blocked else 'truncate',book_index=book,
                first_triggering_level=level,sampled_emission_counts=a,eligible_counts=e,
                executed_emission_counts=used))

    def capacity(self, region, rows, slots):self.padded[region]+=rows*slots

    def summary(self):
        return dict(ceiling_mode=self.ceiling_mode,windows_capped=self.capped,emissions_removed=self.removed,
            capped_percent=100*self.capped/self.examined if self.examined else None,
            windows_examined=self.examined,windows_submitted=self.submitted,
            per_level_windows_observed=dict(self.level_observations),
            metadata_coverage_percent=100*self.examined/self.submitted if self.submitted else None,windows_skipped=self.skipped,
            distinct_source_windows_skipped=len(self._sources),skip_percent=100*self.skipped/self.examined if self.examined else None,
            batches_with_skip=self.batches,per_level_trigger_counts=dict(self.level_triggers),
            sampled_coarse_sequence_lengths={level:_length_summary(h) for level,h in self.sampled_lengths.items()},
            actual_coarse_token_volume=dict(self.actual),padded_coarse_token_volume=dict(self.padded))

    def flush(self):
        if self.pending:
            with self.path.open('a') as f:
                f.writelines(json.dumps(x)+'\n' for x in self.pending)
            self.pending.clear()


def compact_replay_stats(stats):
    fields = {'calls', 'hits', 'replays', 'captures', 'shapes', 'capture_ms',
              'preparation_calls', 'preparation_hits', 'preparation_shapes'}
    regions = {name: {key: value for key, value in stats[name].items() if key in fields}
               for name in ('upstream', 'preparation', 'layout', 'result') if stats.get(name) is not None}
    for name in ('backend', 'coarse_bucket_size', 'execution_protocol', 'native_calls'):
        if name in stats:
            regions[name] = stats[name]
    return regions


from contextlib import contextmanager
@contextmanager
def buffered_telemetry(trackers):
    try:yield
    finally:
        for tracker in trackers.values():tracker.flush()
