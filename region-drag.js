import * as THREE from './vendor/three.module.js';
const copy=x=>JSON.parse(JSON.stringify(x));
export function installRegionDrag({canvas,camera,controls,getTargets,getFindings,getTooth,getAnchor,getModule,preview,commit,gripLayer}){
 let enabled=false,drag=null;const ray=new THREE.Raycaster(),pointer=new THREE.Vector2();ray.params.Line.threshold=.8;
 function cast(e){const r=canvas.getBoundingClientRect();pointer.set((e.clientX-r.left)/r.width*2-1,-(e.clientY-r.top)/r.height*2+1);ray.setFromCamera(pointer,camera)}
 function state(active){window.dispatchEvent(new CustomEvent('dental-region-drag-state',{detail:{active}}))}
 function release(cancel=false){if(!drag)return;const d=drag;drag=null;try{canvas.releasePointerCapture(d.pointerId)}catch{}controls.enabled=true;canvas.classList.remove('dragging');state(false);if(cancel||!d.moved){preview(d.original);$('#dragStatus').textContent=cancel?'Đã hủy lần kéo.':'Kéo nút tâm hoặc đường bao để dịch vùng.';return}commit({id:d.id,patch:d.patch,role:d.role})}
 const $=s=>document.querySelector(s);
 function startDrag(e,forcedMeta=null){if(!enabled||e.button!==0)return;cast(e);const hits=ray.intersectObjects(getTargets(),true).filter(h=>h.object.userData.dragRole);hits.sort((a,b)=>(a.object.isLine?1:0)-(b.object.isLine?1:0)||a.distance-b.distance);const hit=hits[0];if(!hit&&!forcedMeta)return;const meta=forcedMeta||hit.object.userData,list=getFindings(),f=list.find(x=>x.id===meta.findingId),tooth=getTooth(f?.tooth);if(!f||!tooth)return;const anchor=getAnchor(f);if(!anchor)return;
 const role=meta.dragRole,point=role==='reference'||role==='bone'?anchor.landmarkPoints[role].clone():anchor.point.clone();let planeNormal=role==='resize'||role==='rotate'?anchor.normal.clone():camera.getWorldDirection(new THREE.Vector3());const plane=new THREE.Plane().setFromNormalAndCoplanarPoint(planeNormal,point),start=ray.ray.intersectPlane(plane,new THREE.Vector3());if(!start)return;e.preventDefault();e.stopImmediatePropagation();controls.enabled=false;canvas.setPointerCapture(e.pointerId);canvas.classList.add('dragging');drag={id:f.id,pointerId:e.pointerId,role,base:copy(f),original:copy(list),point,anchor,plane,start:start.clone(),screen:[e.clientX,e.clientY],moved:false,tooth,patch:{}};state(true);$('#dragStatus').textContent='Đang kéo · thả để giữ · Esc để hủy.';
 }
 canvas.addEventListener('pointerdown',e=>startDrag(e),true);
 gripLayer?.addEventListener('pointerdown',e=>{const button=e.target.closest('[data-drag-role]');if(button)startDrag(e,{findingId:button.dataset.findingId,dragRole:button.dataset.dragRole})},true);
 canvas.addEventListener('pointermove',e=>{if(!drag||drag.pointerId!==e.pointerId)return;e.preventDefault();e.stopImmediatePropagation();cast(e);const now=ray.ray.intersectPlane(drag.plane,new THREE.Vector3());if(!now)return;if(Math.hypot(e.clientX-drag.screen[0],e.clientY-drag.screen[1])<2&&!drag.moved)return;
 const d=drag,f=copy(d.base),delta=now.clone().sub(d.start),inverse=d.tooth.matrixWorld.clone().invert(),local=p=>p.clone().applyMatrix4(inverse).toArray();let patch={};
 if(d.role==='resize'){const start=d.start.distanceTo(d.point);if(start<.1)return;patch.size=Math.max(.3,Math.min(3,(d.base.size||1)*now.distanceTo(d.point)/start))}
 else if(d.role==='rotate'){const q=new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0,0,1),d.anchor.normal).invert();const a=d.start.clone().sub(d.point).applyQuaternion(q),b=now.clone().sub(d.point).applyQuaternion(q);let angle=(d.base.angle||0)+(Math.atan2(b.y,b.x)-Math.atan2(a.y,a.x))*180/Math.PI;patch.angle=((angle+540)%360)-180}
 else if(d.role==='reference'||d.role==='bone'||getModule()==='bone'){
 const pts=d.anchor.landmarkPoints;if(!pts)return;const ref=pts.reference.clone(),edge=pts.bone.clone();if(d.role==='reference')ref.add(delta);else if(d.role==='bone')edge.add(delta);else{ref.add(delta);edge.add(delta)}patch={landmark_anchors:{reference:local(ref),bone:local(edge)},landmarks:{reference:0,bone:0},offset:[0,0,0],anchor_local:local(ref.clone().lerp(edge,.5)),normal_local:d.anchor.normal.clone().transformDirection(inverse).toArray()};
 }else{
 let point=d.point.clone().add(delta),normal=d.anchor.normal.clone();const surface=['caries','resorption','fracture','surface'].includes(getModule());if(surface){const origin=point.clone().addScaledVector(normal,40),snapRay=new THREE.Raycaster(origin,normal.clone().negate(),0,100),hit=snapRay.intersectObject(d.tooth)[0];if(!hit)return;point=hit.point.clone();normal=hit.face.normal.clone().transformDirection(d.tooth.matrixWorld)}patch={anchor_local:local(point),normal_local:normal.clone().transformDirection(inverse).toArray(),offset:[0,0,0]};
 }
 Object.assign(f,patch);const list=copy(d.original),index=list.findIndex(x=>x.id===f.id);list[index]=f;d.patch=patch;d.moved=true;preview(list);
 },true);
 canvas.addEventListener('pointerup',e=>{if(!drag||drag.pointerId!==e.pointerId)return;e.preventDefault();e.stopImmediatePropagation();release()},true);
 canvas.addEventListener('pointercancel',()=>release(true),true);canvas.addEventListener('lostpointercapture',()=>{if(drag)release(true)});
 window.addEventListener('keydown',e=>{if(e.key==='Escape'&&drag){e.preventDefault();e.stopImmediatePropagation();release(true)}},true);
 window.addEventListener('dental-region-drag-mode',e=>{enabled=!!e.detail.enabled;if(!enabled)release(true);canvas.classList.toggle('region-editing',enabled)});
 return{isDragging:()=>!!drag};
}
