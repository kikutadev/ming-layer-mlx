"""Prepare existing upstream benchmark inputs, not newly generated artwork.
Exact original/crop provenance recorded before inference. Source assets stay
in the pinned upstream checkout. New original art must use ego.
"""
from pathlib import Path
import hashlib,json
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
ASSET=ROOT/'research/upstream/assets'
OUT=ROOT/'outputs/inputs/gallery';OUT.mkdir(parents=True,exist_ok=True)
P=ROOT/'research/prompts'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
# Selected after inspecting the actual sheet, not inferred from filenames.
CASES=[
 ('robot-front','t2i_samples/11_robot_design_sheet.webp',[64,276,682,1072],[
 'Entire screen-left arm, from blue shoulder armor to black articulated fingers, including hidden shoulder connection.',
 'Entire screen-right arm, including shoulder, forearm armor and fingers.',
 'Head with blue casing, gold trim, black display, cyan eyes and antenna. Complete lower head surface at neck.',
 'Blue and gold torso armor including central glowing core and the dark pelvis, without arms or legs. Reconstruct covered joints.',
 'Screen-left articulated leg with thigh, knee, shin armor and foot.',
 'Screen-right articulated leg with thigh, knee, shin armor and foot.',
 'Plain background and floor shadow; remove robot and complete unobstructed floor.'
 ],'Rigid part separation for a modular robot. Move both arms, check joint sockets and absence of duplicate limb silhouettes. Not a completed robot rig.'),
 ('comic-panels','t2i_samples/12_kitten_yarn_comic.webp',None,[
 'Complete top-left comic panel, kitten watching green yarn. Preserve its full rectangular artwork.',
 'Complete top-right comic panel, kitten swatting green yarn, including the SWAT lettering.',
 'Complete bottom-left comic panel, kitten tangling in yarn, including sound effects.',
 'Complete bottom-right comic panel, kitten wrapped in yarn.',
 'White gutters and all panel borders, no panel artwork.'
 ],'Four independent panels. Check text integrity, edge geometry, no cross-panel content.'),
 ('comic-effects','t2i_samples/12_kitten_yarn_comic.webp',[1024,0,2048,1024],[
 'The stylized SWAT sound effect and any motion strokes, preserving exact glyph shapes.',
 'Kitten including its entire fur, paws, ears and tail. Reconstruct any hidden fur.',
 'Complete green yarn ball and loose yarn strand.',
 'Remaining room background and floor without kitten, yarn or lettering.'
 ],'Independent comic effect and character, fur/yarn thin boundaries and clean removal.'),
 ('phone-ad','t2i_samples/07_nova_x1_phone.webp',None,[
 'All white and blue advertising typography, price, small footnote, and call-to-action lettering.',
 'Cyan call-to-action button body, without text.',
 'The complete front-view blue smartphone, preserving its reflective glass and screen graphic.',
 'The complete rear-view smartphone and camera module, including area behind the front phone.',
 'Glowing circular graphics, stars and illuminated floor rings.',
 'Remaining deep-blue background.'
 ],'Banner and product ad. Check lettering, glass reflection appearance, independently move phone. Not physically separated reflections.'),
 ('interior-bbox','layer_samples/bbox_input.png',None,None,'Official bbox prompt. Verify five isolated shelf objects and reconstructed occluded wall/shelf.'),
 ('ui-store','t2i_samples/04_verdant_store.webp',None,[
 'Header logo, navigation text, search/account/cart icons.',
 'Hero section title, copy and call-to-action buttons.',
 'Hero photograph of amber bottles and foliage, separated from background.',
 'Category tiles including their product photographs and labels.',
 'Product listing thumbnails, product names and pricing.',
 'Remaining page backgrounds, dividers and layout without foreground content.'
 ],'Web design editing. Check readable glyphs, geometry, and row alignment; not reconstructed HTML.'),
 ('ui-dashboard','t2i_samples/09_nexus_vr_dashboard.webp',None,[
 'Navigation sidebar with icons and labels.',
 'Main hero artwork and its title/play button.',
 'Game cards and card labels in the center.',
 'Right-hand friends/activity panel.',
 'Bottom navigation and status controls.',
 'Remaining dark interface background and neon frame.'
 ],'Dense UI and game HUD components, text and geometry.'),
 ('portrait-steam','t2i_samples/14_chai_vendor_portrait.webp',None,[
 'Visible foreground white translucent steam rising around the cups and in front of the man. Preserve delicate opacity.',
 'Foreground cups and tea-making vessels, including occluded rims.',
 'The complete man with face, hair, blue shirt, hands and arms. Reconstruct hidden shirt behind steam.',
 'Remaining photographic interior background and work surface, without person or vessels.'
 ],'Photoreal portrait and soft alpha. Steam decomposition is a hypothesis; require visual proof on dark and light backgrounds.'),
 ('fashion-design','t2i_samples/01_fashion_aurel.webp',None,[
 'All typography and page labels.',
 'Upper large fashion photo of the person in a pale coat and its photo background.',
 'Lower product photos of the handbag, light coat and shoes.',
 'Page dividers and decorative elements.',
 'Remaining light page background.'
 ],'Magazine-like layout / editorial graphics. Typography and sharp layout accuracy.'),
 ('cabin-autumn','t2i_samples/10_four_seasons_cabin.jpg',[1024,0,1536,1450],[
 'Foreground vegetation and ground cover including fallen leaves.',
 'The complete wooden cabin, including hidden sides behind vegetation.',
 'Midground deciduous trees and distant woodland.',
 'Remaining sky and landscape background.'
 ],'Depth separation for a scene. Source is one autumn panel of an official reference; narrow crop is a deliberate aspect-ratio test.')
]
records=[]
for id,rel,box,layers,criterion in CASES:
 src=ASSET/rel
 im=Image.open(src).convert('RGB')
 if box:im=im.crop(tuple(box))
 dst=OUT/(id+'.png');im.save(dst)
 if layers is None:
  prompt=(ASSET/'layer_samples/bbox_prompt.txt').read_text()
  count=6
 else:
  count=len(layers)
  prompt=f'Decompose this image into {count} layers with the following specifications:\n\nNumber of layers: {count}\n'+''.join(f'Layer {i}: {v} Preserve exact original coordinates and design. Transparent outside the layer except background.\n' for i,v in enumerate(layers,1))
 if id=='cabin-autumn':
  criterion+=' Caption and blurred footer excluded by crop; a landscape-format game background requires different artwork.'
 pp=P/f'gallery-{id}.txt';pp.write_text(prompt)
 records.append(dict(id=id,source_kind='official upstream example',upstream_revision='041945f5c36d20cbf0fc6debc0a810a747e19644',source='assets/'+rel,source_sha256=sha(src),crop=box,input=str(dst.relative_to(ROOT)),input_sha256=sha(dst),size=list(im.size),prompt=str(pp.relative_to(ROOT)),num_layers=count,resolution=512,steps=12,cfg=2,seed=42,acceptance=criterion,status='prepared_not_run'))
(ROOT/'research/gallery/reference-cases.json').write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n')
print('Prepared',len(records),'reference inputs')
