"""训练期内存数据增强。

生成 address/scene/book/game/movie 的合成样本，不写 train.json/dev.json。
生成结果直接拼到训练 Dataset 的 samples 列表中。
"""
import random


_CITY_DISTRICTS = [
    ("浙江省", "杭州市", "西湖区"), ("浙江省", "杭州市", "上城区"), ("浙江省", "杭州市", "滨江区"),
    ("江苏省", "南京市", "鼓楼区"), ("江苏省", "南京市", "秦淮区"),
    ("广东省", "广州市", "天河区"), ("广东省", "广州市", "越秀区"),
    ("四川省", "成都市", "武侯区"), ("四川省", "成都市", "锦江区"),
    ("山东省", "济南市", "历下区"), ("山东省", "济南市", "市中区"),
    ("湖北省", "武汉市", "洪山区"), ("湖北省", "武汉市", "武昌区"),
    ("湖南省", "长沙市", "岳麓区"), ("湖南省", "长沙市", "芙蓉区"),
    ("江苏省", "苏州市", "姑苏区"), ("江苏省", "苏州市", "吴中区"),
    ("浙江省", "宁波市", "海曙区"), ("浙江省", "宁波市", "江北区"),
    ("山东省", "青岛市", "市南区"), ("山东省", "青岛市", "市北区"),
]
_PROVINCES = [
    "浙江省", "江苏省", "广东省", "四川省", "山东省",
    "河南省", "湖北省", "湖南省", "福建省", "安徽省",
]
_ROADS = [
    "文三路", "中山路", "解放路", "人民路", "建设路",
    "和平路", "中山大道", "世纪大道", "天府大道", "光谷大道",
    "中关村南大街", "科技园路", "创业路", "滨河路", "望江路", "学院路",
]
_ADDRESS_SUFFIXES = ["号", "号院", "号楼"]
_AREAS = [
    "幸福小区", "阳光花园", "世纪广场", "国际大厦", "金融中心",
    "青年公寓", "山水山庄", "科技园", "软件园", "产业园",
]
_ADDRESS_CONTEXTS = [
    "我的住址是{address}。",
    "请把快递寄到{address}。",
    "公司位于{address}。",
    "他来自{address}。",
    "会议地点在{address}。",
    "目的地是{address}。",
    "该店铺地址为{address}。",
    "你可以导航到{address}。",
    "该机构注册地址是{address}。",
    "他住在{address}。",
    "包裹收件地址为{address}。",
    "请到{address}办理。",
    "我们的办公地点是{address}。",
]

_SCENES = [
    "黄山", "泰山", "峨眉山", "西湖", "鄱阳湖", "故宫", "长城",
    "大雁塔", "九寨沟", "张家界", "桂林", "鼓浪屿", "布达拉宫",
    "颐和园", "华山", "庐山", "太湖", "千岛湖", "莫高窟", "龙门石窟",
    "衡山", "恒山", "嵩山", "武夷山", "武当山", "五台山", "普陀山",
    "九华山", "雁荡山", "三清山", "长白山", "天山", "昆仑山",
    "祁连山", "贺兰山", "玉龙雪山", "梅里雪山", "四姑娘山",
    "贡嘎山", "稻城亚丁", "黄龙", "漓江", "阳朔", "洞庭湖",
    "青海湖", "纳木错", "羊卓雍措", "喀纳斯湖", "长白山天池",
    "镜泊湖", "云冈石窟", "大足石刻", "天坛", "十三陵", "兵马俑",
    "小雁塔", "鼓浪屿", "泸沽湖", "大理古城", "丽江古城",
    "平遥古城", "凤凰古城", "乌镇", "周庄", "同里", "西塘",
    "宏村", "西递", "婺源", "黄果树瀑布", "德天瀑布", "壶口瀑布",
    "西溪湿地", "良渚古城", "拙政园", "留园", "狮子林", "沧浪亭",
    "虎丘", "寒山寺", "灵隐寺", "雷峰塔", "六和塔", "三坊七巷",
    "天涯海角", "亚龙湾", "蜈支洲岛", "南山寺", "土楼", "云水谣",
    "太姥山", "湄洲岛", "清源山", "开元寺", "龙虎山", "井冈山",
    "武功山", "明月山", "仙女湖", "滕王阁", "神农架", "武当山",
    "恩施大峡谷", "三峡大坝", "东湖", "黄鹤楼", "天柱山",
    "九华山", "琅琊山", "巢湖", "三河古镇", "蓬莱阁", "崂山",
]
_SCENE_CONTEXTS_ONE = [
    "周末我们去了{scene}。",
    "{scene}是当地著名的景点。",
    "游客在{scene}拍照留念。",
    "这次旅行计划包括{scene}。",
    "我最喜欢的景区是{scene}。",
    "他推荐我去{scene}看看。",
    "从市区出发可以很快到达{scene}。",
    "很多人都想去{scene}。",
    "导游带我们参观了{scene}。",
    "下一站是{scene}。",
    "这次活动安排在{scene}附近。",
    "{scene}的风景非常有名。",
]
_SCENE_CONTEXTS_TWO = [
    "这次旅行计划包含{scene1}和{scene2}。",
    "{scene1}与{scene2}都是知名景区。",
    "他先后游览了{scene1}、{scene2}。",
    "从{scene1}到{scene2}大约需要两个小时。",
    "我最想去的两个地方是{scene1}和{scene2}。",
    "这条线路串联了{scene1}和{scene2}。",
    "朋友推荐我去{scene1}，再去{scene2}。",
    "我们比较了{scene1}和{scene2}的风景。",
]


def _make_address_sample(rng):
    province, city, district = rng.choice(_CITY_DISTRICTS)
    road = rng.choice(_ROADS)
    number = rng.randint(1, 999)
    suffix = rng.choice(_ADDRESS_SUFFIXES)
    area = rng.choice(_AREAS)

    template = rng.choice(["formal", "short_road", "area", "full"])
    if template == "formal":
        address = f"{city}{district}{road}{number}{suffix}"
    elif template == "short_road":
        address = f"{road}{number}号"
    elif template == "area":
        address = f"{area}{number}号楼"
    else:
        address = f"{province}{city}{district}{road}{number}{suffix}"

    text = rng.choice(_ADDRESS_CONTEXTS).format(address=address)
    start = text.index(address)
    end = start + len(address) - 1
    return {
        "tokens": list(text),
        "entities": [[start, end, "address"]],
        "text": text,
    }


def _make_scene_sample(rng):
    if rng.random() < 0.30:
        scene1, scene2 = rng.sample(_SCENES, 2)
        text = rng.choice(_SCENE_CONTEXTS_TWO).format(
            scene1=scene1, scene2=scene2
        )
        entities = []
        for scene in (scene1, scene2):
            start = text.index(scene)
            entities.append([start, start + len(scene) - 1, "scene"])
        entities.sort(key=lambda item: item[0])
    else:
        scene = rng.choice(_SCENES)
        text = rng.choice(_SCENE_CONTEXTS_ONE).format(scene=scene)
        start = text.index(scene)
        entities = [[start, start + len(scene) - 1, "scene"]]

    return {
        "tokens": list(text),
        "entities": entities,
        "text": text,
    }


# === 2026-08-22 扩展：book/game/movie 实体增强（知识库实体 + 模板） ===
_BOOKS = [
    "红楼梦", "西游记", "三国演义", "水浒传", "三体", "活着", "围城", "平凡的世界",
    "百年孤独", "战争与和平", "呐喊", "朝花夕拾", "骆驼祥子", "白鹿原", "天龙八部",
    "射雕英雄传", "笑傲江湖", "鹿鼎记", "倚天屠龙记", "神雕侠侣", "鬼吹灯", "盗墓笔记",
]
_GAMES = [
    "王者荣耀", "英雄联盟", "和平精英", "原神", "崩坏", "阴阳师", "梦幻西游",
    "穿越火线", "地下城与勇士", "剑网3", "绝地求生", "守望先锋", "星际争霸", "魔兽世界",
    "炉石传说", "第五人格", "明日方舟", "荒野行动", "QQ飞车", "使命召唤",
]
_MOVIES = [
    "流浪地球", "战狼", "哪吒之魔童降世", "长津湖", "我不是药神", "红海行动",
    "唐人街探案", "湄公河行动", "让子弹飞", "霸王别姬", "大话西游", "少林寺",
    "无间道", "英雄本色", "卧虎藏龙", "功夫", "美人鱼", "夏洛特烦恼", "你好，李焕英",
]
_BOOK_CONTEXTS = [
    "他最近在读《{book}》。", "这本书《{book}》非常有名。", "我推荐你读《{book}》。",
    "《{book}》的作者是谁？", "他花了三天读完了《{book}》。", "图书馆里有《{book}》。",
]
_GAME_CONTEXTS = [
    "他最近在玩{game}这款游戏。", "{game}是一款热门游戏。", "我下载了{game}。",
    "他沉迷于{game}。", "{game}的玩家数量很多。", "你玩过{game}吗？",
]
_MOVIE_CONTEXTS = [
    "他最近看了电影《{movie}》。", "《{movie}》票房很高。", "我推荐你看《{movie}》。",
    "《{movie}》的主演是谁？", "他二刷了《{movie}》。", "电影院正在上映《{movie}》。",
]


def _make_book_sample(rng):
    book = rng.choice(_BOOKS)
    text = rng.choice(_BOOK_CONTEXTS).format(book=book)
    start = text.index(book)
    return {"tokens": list(text), "entities": [[start, start + len(book) - 1, "book"]], "text": text}


def _make_game_sample(rng):
    game = rng.choice(_GAMES)
    text = rng.choice(_GAME_CONTEXTS).format(game=game)
    start = text.index(game)
    return {"tokens": list(text), "entities": [[start, start + len(game) - 1, "game"]], "text": text}


def _make_movie_sample(rng):
    movie = rng.choice(_MOVIES)
    text = rng.choice(_MOVIE_CONTEXTS).format(movie=movie)
    start = text.index(movie)
    return {"tokens": list(text), "entities": [[start, start + len(movie) - 1, "movie"]], "text": text}


def build_augmented_samples(sample_count, seed=None, address_ratio=0.40,
                            seen_texts=None):
    """生成指定数量的合成样本（address/scene/book/game/movie 平衡），自动去重。"""
    rng = random.Random(seed)
    seen = set(seen_texts or [])
    target = max(0, int(sample_count))
    samples = []
    max_attempts = target * 100
    attempts = 0
    while len(samples) < target and attempts < max_attempts:
        attempts += 1
        r = rng.random()
        if r < address_ratio:
            sample = _make_address_sample(rng)
        elif r < address_ratio + 0.30:
            sample = _make_scene_sample(rng)
        elif r < address_ratio + 0.40:
            sample = _make_book_sample(rng)
        elif r < address_ratio + 0.50:
            sample = _make_game_sample(rng)
        else:
            sample = _make_movie_sample(rng)
        text = sample["text"]
        if text in seen:
            continue
        if len(text) > 128:
            continue
        if any(end - start + 1 > 20 for start, end, _ in sample["entities"]):
            continue
        seen.add(text)
        samples.append(sample)
    return samples


def build_substitution_samples(samples, count, seed=None, seen_texts=None):
    """实体替换增强：取真实训练句中 address/scene/book/game/movie 实体，
    用知识库同类型实体替换，保留自然上下文分布与其余标签。
    替换后其他实体的位置自动平移。
    """
    rng = random.Random(seed)
    seen = set(seen_texts or [])

    # 知识库实体池（address 由 Gazetteer 省市/区/路名拼接生成）
    address_pool = []
    for province, city, district in _CITY_DISTRICTS:
        road = rng.choice(_ROADS)
        address_pool.append(f"{city}{district}{road}{rng.randint(1, 999)}号")
        address_pool.append(f"{province}{city}{district}{road}{rng.randint(1, 999)}号院")
    pools = {
        "address": address_pool,
        "scene": _SCENES,
        "book": _BOOKS,
        "game": _GAMES,
        "movie": _MOVIES,
    }

    candidates = []
    for s in samples:
        for st, en, t in s.get("entities", []):
            if t in pools and en - st + 1 <= 20:
                candidates.append((s, st, en, t))
    rng.shuffle(candidates)

    out = []
    attempts = 0
    max_attempts = len(candidates) * 3
    while len(out) < count and candidates and attempts < max_attempts:
        attempts += 1
        s, st, en, t = candidates[attempts % len(candidates)]
        new_ent = rng.choice(pools[t])
        new_text = s["text"][:st] + new_ent + s["text"][en + 1:]
        if len(new_text) > 128 or new_text in seen:
            continue
        delta = len(new_ent) - (en - st + 1)
        ents = []
        for a, b, tt in s["entities"]:
            if a == st and b == en:
                ents.append([st, st + len(new_ent) - 1, t])
            elif a > en:
                ents.append([a + delta, b + delta, tt])
            else:
                ents.append([a, b, tt])
        seen.add(new_text)
        out.append({"tokens": list(new_text), "entities": ents, "text": new_text})
    return out
