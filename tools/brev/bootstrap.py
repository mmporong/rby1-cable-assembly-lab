from pathlib import Path
import hashlib
import json
import numpy as np
from rby1_cable_assembly import baseline, height_baseline

CAPTURE = baseline.RuntimeVideoRecorder.capture


def audited_capture(self, control_step, snapshot):
    CAPTURE(self, control_step, snapshot)
    phase = self.frame_records[-1]['phase_name']
    tag = ('initial' if control_step == 0 else
           'settled' if control_step >= 60 else None)
    if phase in ('check_lift', 'align', 'insert'):
        tag = 'pickup'
    if snapshot is not None and baseline._single_true(snapshot.get('terminal_mask')):
        tag = 'terminal'
    completed = getattr(self, '_tabletop_audits', set())
    if tag is None or tag in completed:
        return
    from pxr import Gf
    from PIL import Image
    folder = self.output_dir / 'scene-audit' / tag
    folder.mkdir(parents=True, exist_ok=False)
    old_matrix, old_focal = self._camera_transform.Get(), self._camera_focal_length.Get()
    def state():
        return [np.asarray(v.detach().cpu()).copy() for v in (
            self.env.robot.root_physx_view.get_dof_positions(),
            self.env.plug.root_physx_view.get_transforms(),
            self.env.socket.root_physx_view.get_transforms(),
            self.env._cable_link_view.get_transforms())]
    before, time_before = state(), float(self.env.sim.current_time)
    top = float(self.env.cfg.rj45_task['table']['top_height_m'])
    views = [dict(name='floor-overview', eye=(2.4,-1.7,1.65), look=(.5,-.05,.65), focal=26.),
             dict(name='tabletop', eye=(1.45,-.70,1.55), look=(.65,-.03,top), focal=40.)]
    frames = []
    try:
        for v in views:
            self._camera_transform.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*v['eye']), Gf.Vec3d(*v['look']), Gf.Vec3d(0,0,1)).GetInverse())
            self._camera_focal_length.Set(v['focal'])
            for _ in range(3): self.env.sim.render()
            rgb = np.asarray(self.annotator.get_data())[:,:,:3]
            assert rgb.dtype == np.uint8 and rgb.std() > 1
            p = folder / (v['name'] + '.png')
            Image.fromarray(rgb).save(p)
            frames.append({**v, 'path':str(p), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()})
    finally:
        self._camera_transform.Set(old_matrix)
        self._camera_focal_length.Set(old_focal)
        self.env.sim.render()
    differences = [float(np.max(np.abs(a-b))) for a,b in zip(before,state())]
    assert differences == [0.,0.,0.,0.]
    assert time_before == float(self.env.sim.current_time)
    report = dict(control_step=control_step, phase=phase, render_only=True,
                  state_max_abs_differences=differences, timestamp_s=time_before,
                  physical_cable=self.env.physical_cable_measurement(),
                  object_poses_socket_plug=[self.env.socket.root_physx_view.get_transforms().detach().cpu().tolist(),
                                           self.env.plug.root_physx_view.get_transforms().detach().cpu().tolist()],
                  frames=frames)
    (folder/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    completed.add(tag)
    self._tabletop_audits = completed


baseline.RuntimeVideoRecorder.capture = audited_capture
raise SystemExit(height_baseline.main())
