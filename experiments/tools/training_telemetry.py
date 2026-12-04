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
    def __init__(self, path, *, model_name, book_offsets=(), levels=1):
        self.path=path;self.model_name=model_name;self.books=book_offsets;self.levels=levels
        self.step=0;self.context=[];self.submitted=0;self.level_observations=Counter();self.examined=0;self.skipped=0;self.batches=0
        self.level_triggers=Counter({i:0 for i in range(levels)});self.actual=Counter();self.padded=Counter()
        self._seen=set();self._skipped=set();self._last_skip_step=None;self._sources=set();self.pending=[]
        self.sampled_lengths={}

    def begin(self, step, context):
        if step!=self.step:self._seen.clear();self._skipped.clear()
        self.step=step;self.context=context;self.submitted+=len(context)

    def observe(self, level, counts, eligible, first, rejected, ceiling):
        """All arguments are Python values read through existing route metadata."""
        self.level_observations[level]+=len(counts)
        if counts:self.sampled_lengths.setdefault(level,Counter()).update(n for row in counts for n in row)
        for row,(a,e,representatives,blocked) in enumerate(zip(counts,eligible,first,rejected)):
            identity=self.context[row];key=(self.step,identity['batch_row'])
            if key not in self._seen:self.examined+=1;self._seen.add(key)
            if not blocked and not (self.levels>1 and level==0):
                self.actual[f'selected_level{level}']+=a[0]
                self.actual[f'reward_level{level}']+=sum(n for i,n in enumerate(a) if i and representatives[i]==i)
            if not any(n > int(opportunities*ceiling) for n,opportunities in zip(a,e)):continue
            self.level_triggers[level]+=1
            if key in self._skipped:continue
            self._skipped.add(key);self.skipped+=1
            if self._last_skip_step!=self.step:self.batches+=1;self._last_skip_step=self.step
            start=identity['source_byte_offset'];self._sources.add(start)
            book=bisect.bisect_right(self.books,start)-1 if len(self.books) else None
            self.pending.append(dict(model=self.model_name,step=self.step,**identity,
                book_index=book,first_triggering_level=level,sampled_emission_counts=a,eligible_counts=e))

    def volumes(self,level,counts,eligible,first,rejected):
        for a,representatives,blocked in zip(counts,first,rejected):
            if blocked:continue
            self.actual[f'selected_level{level}']+=a[0]
            self.actual[f'reward_level{level}']+=sum(n for i,n in enumerate(a) if i and representatives[i]==i)

    def capacity(self, region, rows, slots):self.padded[region]+=rows*slots

    def summary(self):
        return dict(windows_examined=self.examined,windows_submitted=self.submitted,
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
    fields={'calls','hits','replays','captures','evictions','shapes','capture_ms','compatible_hits','logical_rows','physical_rows','logical_token_slots','physical_token_slots','reward_only_captures','prepared_other_capacity'}
    regions={name:None if stats.get(name) is None else {k:v for k,v in stats[name].items() if k in fields}
             for name in ('selected','reward','upstream','layout','result')}
    allocation = stats.get('allocation') or {}
    native_reasons = Counter(missing_compatible_graph=0, cost_based_bypass=0)
    for row in allocation.get('native_reasons', ()):
        native_reasons[row['reason']] += row['calls']
    regions['native_reasons'] = dict(native_reasons)
    if 'role_calls' in allocation:
        regions['role_calls'] = dict(allocation['role_calls'])
        regions['role_native'] = dict(allocation.get('role_native', {}))
        role_reasons = {role: Counter(missing_compatible_graph=0, cost_based_bypass=0)
                        for role in allocation['role_calls']}
        for row in allocation.get('role_native_reasons', ()):
            if row['role'] not in role_reasons:
                role_reasons[row['role']] = Counter(missing_compatible_graph=0, cost_based_bypass=0)
            role_reasons[row['role']][row['reason']] += row['calls']
        regions['role_native_reasons'] = {role: dict(counts) for role, counts in role_reasons.items()}
        replays = Counter()
        for row in allocation.get('role_served', ()):
            replays[row['role']] += row['calls']
        regions['role_replays'] = dict(replays)
    if stats.get('execution_protocol') is not None:
        regions['execution_protocol'] = stats['execution_protocol']
    return regions


from contextlib import contextmanager
@contextmanager
def buffered_telemetry(trackers):
    try:yield
    finally:
        for tracker in trackers.values():tracker.flush()
