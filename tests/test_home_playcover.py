"""Replay only the masked control regions from a PlayCover home session."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import cv2
from ok.feature.FeatureSet import FeatureSet

from src.config import config
from src.data.home_buildings import HomeBuilding
from src.data.home_recipes import RECIPES_BY_BUILDING
from src.data.lang import get_lang_accessor
from src.home.buildings import BuildingNavigator
from src.home.production import ProductionPanel, count_idle_slots
from src.home.workshop import Workshop
from src.image import home_sales as sales
from src.image.home_order_board import board_row
from src.image.home_recipes import active_recipe_tab, find_recipe_cards, matches_recipe_detail
from src.tasks.onetime.home_daily_task import HomeDailyTask
from tests.test_home_fixtures import screen_executor


def _frame(name):
    frame = cv2.imread(str(Path(__file__).parent / "fixtures" / "home_playcover" / f"{name}.png"))
    assert frame is not None
    return frame


@unittest.skipUnless(sys.platform == "darwin", "PlayCover layout")
class HomePlayCoverTests(unittest.TestCase):
    def test_scaled_ingredient_dialog_keeps_selection_and_use_coordinates(self):
        from src.image.home_recipes import material_choice_info, material_frame, material_point, material_slot_selected

        frame = cv2.imread(str(Path(__file__).parent / "fixtures/home_playcover/ingredients.webp"))
        self.assertIsNone(material_choice_info(frame))
        image = material_frame(frame)
        self.assertIsNotNone(material_choice_info(image))
        self.assertTrue(material_slot_selected(image, 657))
        self.assertFalse(material_slot_selected(image, 1249))
        x, y = material_point(0.729, 0.694, True)
        self.assertAlmostEqual(x * 640, 503, delta=2)
        self.assertAlmostEqual(y * 360, 267, delta=2)
        self.assertIs(material_frame(image), image)

    def test_enlarged_compact_cards_keep_distinct_targets(self):
        frame = cv2.imread(str(Path(__file__).parent / "fixtures/home_playcover/product_cards.jpg"))
        building = HomeBuilding.WORKSHOP
        for name, x, y in (("铁艺花园雕塑", 984, 677), ("旋转小马音乐盒", 821, 677), ("公正之仪摆件", 1147, 298)):
            recipe = next(r for r in RECIPES_BY_BUILDING[building].values() if r.name == name)
            card = find_recipe_cards(frame, recipe, building)[0]
            self.assertAlmostEqual(card.center()[0], x, delta=4)
            self.assertAlmostEqual(card.center()[1], y, delta=4)

    def test_submit_buttons_are_not_extra_gold_badges(self):
        cards = board_row(_frame("orders"))
        self.assertEqual([(c.tier, c.ready) for c in cards], [(3, True), (3, False), (2, False), (1, True)])

    def test_four_idle_slots(self):
        executor = Mock(feature_set=FeatureSet(debug=False, coco_json=None, **config["template_matching"]))
        executor.method.width, executor.method.height = 1920, 1080
        executor.device_manager.supported_ratio = 16 / 9
        task = HomeDailyTask(executor, Mock(tr=str))
        self.assertEqual(count_idle_slots(task, _frame("production")), 4)

    def test_recipe_tabs(self):
        self.assertEqual(active_recipe_tab(_frame("production"), HomeBuilding.WORKBENCH), 301)

    def test_recipe_detail_matches_selected_card(self):
        book = _frame("recipes")
        building = HomeBuilding.WORKBENCH
        recipe = RECIPES_BY_BUILDING[building]["softwood_board"]
        self.assertEqual(active_recipe_tab(book, building), recipe.tab_id)
        self.assertTrue(find_recipe_cards(book, recipe, building))
        self.assertTrue(matches_recipe_detail(book, recipe, building))
        self.assertFalse(matches_recipe_detail(_frame("production"), recipe, building))

    def test_preview_and_start_require_stable_slot_change(self):
        executor = screen_executor()
        executor.feature_set = FeatureSet(debug=False, coco_json=None, **config["template_matching"])
        executor.interaction.prefers_quantity_buttons = True
        task = HomeDailyTask(executor, Mock(tr=str))
        task.lang = get_lang_accessor("zh_CN")
        task.click, task.sleep = Mock(), Mock()
        task.active_time = Mock(return_value=1.0)
        panel = ProductionPanel(BuildingNavigator(task), HomeBuilding.WORKBENCH)
        recipe = RECIPES_BY_BUILDING[panel.building]["softwood_board"]
        book = _frame("recipes")
        self.assertTrue(panel.on_recipe(book, recipe))
        self.assertTrue(Workshop._wood_matches(book, 300000))
        self.assertEqual(panel._quantity(book), 1)
        # Simulate a new occupied slot by covering the first idle icon after the mocked click.
        occupied = book.copy()
        occupied[560:650, 230:340] = 0
        task.loop = Mock(side_effect=[[book, book], [occupied, occupied]])
        result = panel.start_batch(recipe, 1, inputs=((300000, 3),), expected_free=4)
        self.assertEqual(result.quantity, 1)
        task.click.assert_called_once()
        x, y = task.click.call_args.args
        self.assertTrue(0.79 < x < 0.89 and 0.83 < y < 0.87)

    def test_market_journal_requires_all_three_up_arrows(self):
        frame = _frame("journal")
        self.assertEqual(sales.journal_event(frame).tags, {120, 127, 115})
        frame[327:380, 780:820] = 0
        self.assertIsNone(sales.journal_event(frame))

    def test_max_mode_requires_check_and_sale_button(self):
        frame = _frame("panel")
        self.assertIs(sales.sale_mode(frame), False)
        self.assertIs(sales.sale_mode(_frame("quantity")), True)
        frame[855:890, 1620:1770] = 0
        self.assertIsNone(sales.sale_mode(frame))
