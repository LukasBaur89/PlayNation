import urllib.request, urllib.parse, xml.etree.ElementTree as ET, sys
base = 'http://download.opencontent.netflix.com.s3.amazonaws.com/'
ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
def ls_page(prefix, maxk=1000):
    url = base + '?list-type=2&prefix=' + urllib.parse.quote(prefix) + '&max-keys=%d' % maxk
    with urllib.request.urlopen(url, timeout=60) as r: root = ET.fromstring(r.read())
    return [(c.find('s3:Key', ns).text, int(c.find('s3:Size', ns).text)) for c in root.findall('.//s3:Contents', ns)], root.find('s3:IsTruncated', ns).text
for p in ['Meridian/tiffs/', 'Chimera/tiffs/', 'CosmosLaundromat/exr/', 'sparks/HDR10_1000nit_PQ_2020_image_sequence/']:
    items, trunc = ls_page(p)
    print('===', p, 'n(first1000)', len(items), 'trunc', trunc)
    for k, s in items[:4] + items[6000:6004]:
        print('  %8.1f MB  %s' % (s / 1e6, k))
