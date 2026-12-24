import urllib.request, urllib.parse, xml.etree.ElementTree as ET, sys
base = 'http://download.opencontent.netflix.com.s3.amazonaws.com/'
ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}
def ls_all(prefix):
    token = None; items = []
    while True:
        url = base + '?list-type=2&prefix=' + urllib.parse.quote(prefix) + '&max-keys=1000'
        if token: url += '&continuation-token=' + urllib.parse.quote(token)
        with urllib.request.urlopen(url, timeout=60) as r:
            root = ET.fromstring(r.read())
        for c in root.findall('.//s3:Contents', ns):
            items.append((c.find('s3:Key', ns).text, int(c.find('s3:Size', ns).text)))
        t = root.find('s3:NextContinuationToken', ns)
        if t is None: break
        token = t.text
    return items
prefix = 'sparks/HDR10_1000nit_PQ_2020_image_sequence/'
items = ls_all(prefix)
print('n', len(items), 'totalGB', round(sum(s for _, s in items) / 1e9, 2))
names = sorted(k.split('/')[-1] for k, _ in items)
print('first', names[:3], 'last', names[-3:])
print('all contiguous 00000..%05d?' % (len(names) - 1), names[0].endswith('00000.tif'), names[-1].endswith('%05d.tif' % (len(names) - 1)))
